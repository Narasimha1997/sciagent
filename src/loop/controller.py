import asyncio
import logging
import sqlite3
import sys
from collections.abc import Callable, Iterable
from contextlib import suppress
from datetime import UTC, datetime
from time import monotonic
from typing import TextIO
from uuid import uuid4

from src.context import ContextBudgetError, ContextManager, ContextPolicy, ModelContext
from src.context.budget import TokenCounter, byte_count
from src.context.renderer import data
from src.loop.budget import LoopPolicy, allowance, can_revise, charge, exhausted
from src.loop.console import ConsoleStream, RunView
from src.loop.evaluator import Reviewer, evaluate, fingerprint
from src.loop.executor import Executor, SandboxFactory, sandbox_factory
from src.loop.model import INSTRUCTIONS, Model, ModelReply, StreamingModel
from src.loop.strategy import duplicate, guidance
from src.memory import MemoryManager, MemoryStore
from src.sandbox import InputFile, SandboxConfig
from src.types.actions import AgentStep, ExecuteCode, FinalAnswer
from src.types.events import EventType, LoopEvent
from src.types.memory import Task
from src.types.observations import Observation
from src.types.state import (
    AgentState,
    Budget,
    RunRequest,
    RunResult,
    RunStatus,
    StopReason,
    Usage,
)
from src.web import DocumentReader, Search

_SCHEMA_BYTES = len(str(AgentStep.model_json_schema()).encode()) + 512


def _storage_failure(run_id: str, usage: Usage, gaps: tuple[str, ...]) -> RunResult:
    return RunResult(
        run_id=run_id,
        status=RunStatus.FAILED,
        stop_reason=StopReason.FATAL_ERROR,
        usage=usage,
        diagnostic="Checkpoint unavailable. Recovery may be incomplete.",
        answer=None,
        findings=(),
        unresolved=gaps,
        artifact_ids=(),
        evidence_ids=(),
    )


class AgentLoop:
    def __init__(
        self,
        model: Model,
        store: MemoryStore,
        *,
        budget: Budget | None = None,
        policy: LoopPolicy | None = None,
        context_policy: ContextPolicy | None = None,
        count_tokens: TokenCounter = byte_count,
        sandbox_config: SandboxConfig | None = None,
        factory: SandboxFactory | None = sandbox_factory,
        search: Search | None = None,
        documents: DocumentReader | None = None,
        inputs: Iterable[InputFile] = (),
        checker: Reviewer | None = None,
        stream: TextIO | bool = False,
        view: RunView | None = None,
        on_event: Callable[[LoopEvent], None] | None = None,
        clock: Callable[[], float] = monotonic,
    ):
        self.model = model
        self.store = store
        self.budget = budget or Budget()
        self.policy = policy or LoopPolicy()
        self.context_policy = context_policy or ContextPolicy()
        self.count_tokens = count_tokens
        self.sandbox_config = sandbox_config or SandboxConfig()
        self.factory = factory
        self.search = search
        self.documents = documents
        self.inputs = {item.filename: item for item in inputs}
        self.checker = checker
        self.stream = (sys.stderr if stream else None) if isinstance(stream, bool) else stream
        self.view = view
        self.on_event = on_event
        self.clock = clock

    def _validate(self, state: AgentState) -> None:
        if state.budget.max_cost_usd is not None and self.policy.pricing is None:
            raise ValueError("A cost budget requires host pricing")
        if any(name not in self.inputs for name in state.input_files):
            raise ValueError("Unknown input file reference")

    async def run(self, request: RunRequest) -> RunResult:
        state = AgentState(
            run_id=uuid4().hex,
            budget=self.budget.constrained_by(request.limits),
            input_files=request.input_files,
        )
        self._validate(state)
        task = Task.model_validate(request.model_dump(exclude={"limits", "input_files"}))
        try:
            memory = self.store.create(state.run_id, task)
        except sqlite3.Error:
            return _storage_failure(state.run_id, state.usage, (task.objective,))
        return await _Run(self, memory, state).run()

    async def resume(self, run_id: str) -> RunResult:
        try:
            state = self.store.checkpoint(run_id)
        except sqlite3.Error:
            return _storage_failure(run_id, Usage(), ("Load the prior run",))
        if state.result is not None:
            return state.result
        state.budget = self.budget.constrained_by(state.budget)
        self._validate(state)
        interruption = max(0.0, (datetime.now(UTC) - state.updated_at).total_seconds())
        state.usage = state.usage.model_copy(
            update={"elapsed_seconds": state.usage.elapsed_seconds + interruption}
        )
        try:
            memory = self.store.resume(run_id)
        except sqlite3.Error:
            return _storage_failure(run_id, state.usage, ("Recover the run",))
        return await _Run(self, memory, state).run()


class _Run:
    def __init__(self, host: AgentLoop, memory: MemoryManager, state: AgentState):
        self.host = host
        self.memory = memory
        self.state = state
        self.policy = host.policy
        self.started = host.clock() - state.usage.elapsed_seconds
        self.executor = Executor(
            memory,
            self.policy,
            host.sandbox_config,
            host.factory,
            tuple(host.inputs[n] for n in state.input_files),
            host.search,
            host.documents,
            host.checker,
        )
        self.console: RunView | None = host.view
        if self.console is None and host.stream is not None:
            self.console = ConsoleStream(host.stream)
        self.context: ContextManager
        self.diagnostic: str | None = None

    def remaining(self) -> float:
        elapsed = self.host.clock() - self.started
        self.state.usage = self.state.usage.model_copy(update={"elapsed_seconds": elapsed})
        return self.state.budget.max_execution_seconds - elapsed

    def emit(
        self,
        kind: EventType,
        detail: str = "",
        *,
        step: AgentStep | None = None,
        observation: Observation | None = None,
    ) -> None:
        state = self.state
        state.updated_at = datetime.now(UTC)
        state.sequence += 1
        event = LoopEvent(
            run_id=state.run_id,
            sequence=state.sequence,
            kind=kind,
            timestamp=state.updated_at,
            step=state.last_step,
            usage=state.usage,
            detail=detail,
        )
        try:
            self.host.store.save_event(event, state, self.memory.revision)
        except (sqlite3.Error, RuntimeError):
            state.sequence -= 1
            raise
        if self.console:
            self.console.event(event, step, observation)
        if self.host.on_event:
            try:
                self.host.on_event(event)
            except Exception:  # noqa: BLE001
                logging.getLogger(__name__).warning("Loop event listener failed")

    async def run(self) -> RunResult:
        result = await self._execute()
        if self.console:
            self.console.finish(result)
        return result

    async def _execute(self) -> RunResult:
        reason = StopReason.FATAL_ERROR
        try:
            try:
                async with asyncio.timeout(max(0, self.remaining())):
                    reason = await self._drive()
            finally:
                await self.executor.close()
        except asyncio.CancelledError:
            reason = StopReason.USER_CANCELLED
        except TimeoutError:
            reason = StopReason.TIME_LIMIT
        except ContextBudgetError:
            reason = StopReason.CONTEXT_LIMIT
        except Exception as exc:  # noqa: BLE001
            reason = StopReason.FATAL_ERROR
            self.diagnostic = f"Run aborted ({type(exc).__name__})."
        try:
            if self.memory.state.pending:
                self.memory.record(
                    len(self.memory.state.trajectory) + 1,
                    Observation(status="unknown", content="Interrupted before result commit"),
                    session_lost=True,
                )
            self.remaining()
            result = self._result(reason)
            self.state.stop_reason = reason
            self.state.last_step = len(self.memory.state.trajectory)
            self.state.status = result.status
            self.state.result = result
            self.emit(EventType.RUN_COMPLETED, reason.value)
            return result
        except (sqlite3.Error, RuntimeError, KeyError):
            return _storage_failure(
                self.state.run_id, self.state.usage, (self.memory.state.task.objective,)
            )

    async def _drive(self) -> StopReason:
        s = self.state
        resumed = bool(s.sequence)
        self.emit(EventType.RUN_RESUMED if resumed else EventType.RUN_STARTED)
        if s.stop_reason:
            return s.stop_reason
        if len(self.memory.state.trajectory) > s.last_step and (reason := self._observe()):
            return reason
        if resumed:
            s.feedback = (
                "Resumed in a fresh sandbox. Prior variables are unavailable. "
                "Check unknown outcomes before continuing. " + s.feedback
            )
        self.context = ContextManager(
            self.memory,
            self.host.context_policy,
            instructions=INSTRUCTIONS,
            tools=self.executor.tools,
            count_tokens=self.host.count_tokens,
        )
        while True:
            self.remaining()
            if reason := exhausted(s):
                return reason
            if not s.retries:
                s.usage = s.usage.model_copy(update={"iterations": s.usage.iterations + 1})
                self.emit(EventType.ITERATION_STARTED)
            view = await self._context()
            self.emit(EventType.CONTEXT_BUILT, str(view.input_tokens))
            decision = await self._decide(view)
            if isinstance(decision, StopReason):
                return decision
            if decision is None:
                continue
            step, inputs, outputs = decision
            self.emit(EventType.DECISION_RECEIVED, step.action.type, step=step)
            try:
                step, skipped = self.executor.prepare(step)
                if repeat := duplicate(self.memory, step):
                    raise ValueError(repeat)
            except ValueError as exc:
                s.feedback = str(exc)[:320]
                signature = fingerprint(step.action.type + s.feedback)
                s.rejection_count = (
                    s.rejection_count + 1 if signature == s.last_rejection else 1
                )
                s.last_rejection = signature
                self.emit(EventType.DECISION_REJECTED, s.feedback)
                if s.rejection_count >= self.policy.repeat_after:
                    return StopReason.STAGNATION
                if s.rejection_count >= self.policy.change_after_errors:
                    s.feedback = "Replan before retrying. " + s.feedback
                    self.emit(EventType.REFLECTION_TRIGGERED, s.feedback)
                continue
            s.last_rejection = ""
            s.rejection_count = 0
            if skipped:
                self.emit(EventType.MEMORY_UPDATE_SKIPPED, skipped)
            if self.remaining() <= 0:
                return StopReason.TIME_LIMIT
            if not isinstance(step.action, FinalAnswer):
                if s.usage.tool_calls >= s.budget.max_tool_calls:
                    return StopReason.TOOL_LIMIT
                s.usage = s.usage.model_copy(update={"tool_calls": s.usage.tool_calls + 1})
            s.feedback = ""
            self.emit(EventType.ACTION_STARTED, step.action.type, step=step)
            remaining = self.remaining()
            if remaining <= 0:
                return StopReason.TIME_LIMIT
            await self.executor.execute(
                self.context,
                step,
                remaining,
                inputs,
                outputs,
                revise=can_revise(s, self.policy, remaining),
            )
            if self.remaining() <= 0:
                return StopReason.TIME_LIMIT
            if reason := self._observe():
                return reason

    async def _context(self) -> ModelContext:
        s = self.state
        seconds = max(0, int(self.remaining()))
        note = data(
            "controller",
            feedback=s.feedback,
            input_files=s.input_files,
            remaining_calls=s.budget.max_model_calls - s.usage.model_calls,
            remaining_tools=s.budget.max_tool_calls - s.usage.tool_calls,
            remaining_tokens=s.budget.max_output_tokens - s.usage.output_tokens,
            remaining_seconds=seconds,
            **guidance(s, self.memory.state, self.policy, seconds),
        )
        extra = self.host.count_tokens(note.model_dump_json()) + 1
        view = self.context.get_context()
        if view.input_tokens + extra > self.context.policy.hard_limit:
            await self.context.compact()
            view = self.context.get_context()
            if view.input_tokens + extra > self.context.policy.hard_limit:
                raise ContextBudgetError("Controller message does not fit")
        return view.model_copy(
            update={
                "messages": (*view.messages, note),
                "input_tokens": view.input_tokens + extra,
                "pressure": self.context.policy.pressure(view.input_tokens + extra),
            }
        )

    async def _decide(
        self, view: ModelContext
    ) -> tuple[AgentStep, int, int] | StopReason | None:
        s = self.state
        if self.remaining() <= 0:
            return StopReason.TIME_LIMIT
        estimate = view.input_tokens
        if self.host.count_tokens is not byte_count:
            estimate = sum(byte_count(m.model_dump_json()) + 1 for m in view.messages)
        estimate += _SCHEMA_BYTES
        cap = allowance(s, self.policy, estimate)
        if cap <= 0:
            return StopReason.COST_LIMIT
        prior = s.usage
        s.usage = charge(prior, self.policy.pricing, estimate, cap, True)
        self.emit(EventType.MODEL_CALLED)
        if self.remaining() <= 0:
            s.usage = prior
            return StopReason.TIME_LIMIT
        try:
            async with asyncio.timeout(self.policy.model_timeout):
                model = self.host.model
                if self.console and isinstance(model, StreamingModel):
                    reply = await model.decide_stream(
                        view, max_output_tokens=cap, on_objective=self.console.objective
                    )
                else:
                    reply = await model.decide(view, max_output_tokens=cap)
        except (TimeoutError, ConnectionError):
            reply = ModelReply(error="transient")
        except ValueError:
            reply = ModelReply(error="invalid")
        inputs = reply.input_tokens if reply.input_tokens is not None else estimate
        outputs = reply.output_tokens if reply.output_tokens is not None else cap
        s.usage = charge(
            prior,
            self.policy.pricing,
            inputs,
            outputs,
            reply.input_tokens is None or reply.output_tokens is None,
        )
        if self.remaining() <= 0:
            return StopReason.TIME_LIMIT
        if outputs > cap:
            return StopReason.TOKEN_LIMIT
        if (
            s.budget.max_cost_usd is not None
            and (s.usage.cost_usd or 0) > s.budget.max_cost_usd
        ):
            return StopReason.COST_LIMIT
        if reply.error is None and reply.step is not None:
            s.retries = s.transient_retries = 0
            return reply.step, inputs, outputs
        error = reply.error or "invalid"
        s.retries += 1
        s.transient_retries += int(error == "transient")
        if error == "invalid":
            s.feedback = reply.diagnostic or "Return a complete, valid AgentStep."
        if error == "refusal":
            s.stop_reason = StopReason.REFUSAL
        elif (
            error == "fatal"
            or s.transient_retries > self.policy.max_transient_retries
            or s.retries - s.transient_retries > self.policy.max_retries
        ):
            self.diagnostic = reply.diagnostic or f"Model request failed ({error})."
            s.stop_reason = StopReason.FATAL_ERROR
        self.emit(EventType.MODEL_FAILED, reply.diagnostic or error)
        if reply.raw:
            with suppress(sqlite3.Error):
                self.host.store.save_failure(s.run_id, s.sequence, reply.raw)
        if s.stop_reason:
            return s.stop_reason
        if reason := exhausted(s):
            return reason
        if error == "transient":
            delay = max(
                min(
                    self.policy.retry_delay * 2 ** (s.transient_retries - 1),
                    self.policy.max_retry_delay,
                ),
                reply.retry_after or 0,
            )
            if delay >= self.remaining():
                return StopReason.TIME_LIMIT
            await asyncio.sleep(delay)
        return None

    def _observe(self) -> StopReason | None:
        s = self.state
        memory = self.memory.state
        step = memory.trajectory[-1]
        if step.step_id != s.last_step + 1:
            raise RuntimeError("Expected one committed action")
        result = self.memory.observation(step.observation_id)
        s.last_step = step.step_id
        success = result.status == "success"
        s.progress, advice, stop = evaluate(s.progress, memory, result, self.policy)
        s.feedback = advice
        if isinstance(step.action.action, FinalAnswer) and success:
            s.stop_reason = (
                StopReason.INSUFFICIENT_EVIDENCE
                if step.action.action.unresolved
                else StopReason.OBJECTIVE_MET
            )
        elif stop:
            s.stop_reason = StopReason.STAGNATION
        self.emit(
            EventType.ACTION_COMPLETED if success else EventType.ACTION_FAILED,
            step.observation_id,
            observation=result,
        )
        if s.stop_reason:
            return s.stop_reason
        if advice:
            self.emit(EventType.REFLECTION_TRIGGERED, advice)
        self.emit(EventType.CHECKPOINT_SAVED)
        return None

    def _result(self, reason: StopReason) -> RunResult:
        memory = self.memory.state
        status = {
            StopReason.OBJECTIVE_MET: RunStatus.COMPLETED,
            StopReason.USER_CANCELLED: RunStatus.CANCELLED,
            StopReason.FATAL_ERROR: RunStatus.FAILED,
        }.get(reason, RunStatus.PARTIAL)
        answer: FinalAnswer | None = None
        if reason in (StopReason.OBJECTIVE_MET, StopReason.INSUFFICIENT_EVIDENCE):
            final = memory.trajectory[-1].action.action
            assert isinstance(final, FinalAnswer)
            answer = final
        facts = [entry for entry in memory.knowledge.values() if entry.status == "supported"]
        evidence = [ref for entry in facts for ref in entry.evidence_ids]
        evidence.extend(
            ref
            for check in memory.verifications
            if check.outcome == "passed"
            and memory.knowledge[check.knowledge_id].status == "supported"
            for ref in check.evidence_ids
        )
        if answer:
            evidence.extend(ref for claim in answer.claims for ref in claim.evidence_ids)
        artifacts: list[str] = []
        for step in memory.trajectory:
            obs = self.memory.observation(step.observation_id)
            artifacts.extend(obs.artifact_ids)
            if (
                not answer
                and obs.status == "success"
                and isinstance(step.action.action, ExecuteCode)
            ):
                evidence.append(step.observation_id)
        if answer:
            gaps = answer.unresolved
        else:
            evidence.extend(memory.sources)
            pending = [
                t.description
                for t in memory.plan
                if t.status in {"pending", "in_progress", "blocked"}
            ]
            gaps = tuple(dict.fromkeys((memory.task.objective, *pending)))
        refs = tuple(dict.fromkeys(evidence))
        passed = [
            check
            for check in memory.verifications
            if check.step_id == len(memory.trajectory) and check.outcome == "passed"
        ]
        unverified = tuple(
            c.statement
            for c in (answer.claims if answer else ())
            if not any(
                check.statement == c.statement
                and check.assumptions == c.assumptions
                and set(check.evidence_ids).issubset(c.evidence_ids)
                for check in passed
            )
        )
        if status == RunStatus.COMPLETED and unverified:
            status = RunStatus.COMPLETED_UNVERIFIED
        draft = feedback = None
        if answer is None:
            for step in reversed(memory.trajectory):
                if isinstance(step.action.action, FinalAnswer):
                    observation = self.memory.observation(step.observation_id)
                    if observation.status == "rejected":
                        draft, feedback = step.action.action, observation.content
                    break
        return RunResult(
            run_id=memory.run_id,
            status=status,
            stop_reason=reason,
            answer=answer,
            findings=tuple(entry.statement for entry in facts),
            evidence_ids=refs,
            verifications=memory.verifications,
            unverified_claims=unverified,
            draft=draft,
            draft_feedback=feedback,
            citations=tuple(
                memory.sources[ref].citation() for ref in refs if ref in memory.sources
            ),
            unresolved=gaps,
            artifact_ids=tuple(dict.fromkeys(artifacts)),
            usage=self.state.usage,
            diagnostic=self.diagnostic or self.executor.diagnostic,
        )
