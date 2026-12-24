import json
from collections.abc import Iterable

from src.context.budget import (
    ContextBudgetError,
    ContextPolicy,
    Pressure,
    TokenCounter,
    byte_count,
)
from src.context.compaction import ResearchSummary, checkpoint, compact_action, reconstruct
from src.context.conversation import Conversation, ModelContext
from src.context.renderer import data, decision, encode, observation, prefix
from src.context.retrieval import changes, retrieve
from src.memory import MemoryManager, WorkingMemory
from src.types.actions import AgentStep, DocumentAction, RecallMemory, WebSearch
from src.types.memory import Task
from src.types.observations import Observation


class ContextManager:
    def __init__(
        self,
        memory: MemoryManager,
        policy: ContextPolicy | None = None,
        *,
        instructions: str = "Investigate the task and cite recorded evidence.",
        tools: Iterable[str] = ("execute_code", "recall_memory", "final_answer"),
        count_tokens: TokenCounter = byte_count,
    ):
        self.memory = memory
        self.policy = policy or ContextPolicy()
        self._view = Conversation(prefix(memory.state.task, instructions, tools), count_tokens)
        self._snapshot = memory.state
        self._pending: AgentStep | None = None
        self._compacted_revision = -1
        self.compactions = 0
        self.summary: ResearchSummary | None = None
        self.initialize(self._snapshot.task)

    def initialize(self, task: Task) -> None:
        state = self.memory.state
        if task != state.task:
            raise ValueError("Task does not match the attached run")
        if state.pending or self._pending:
            raise RuntimeError("Resolve the pending action before rebuilding context")
        if state.revision:
            self._rebuild(state)
            return
        view = Conversation(self._view.prefix, self._view.count)
        view.append(data("workspace", generation=state.session_generation))
        if view.tokens > self.policy.hard_limit:
            raise ContextBudgetError("Instructions and task exceed the hard context limit")
        self._view = view
        self._snapshot = state

    def append_decision(self, step: AgentStep) -> None:
        self._sync()
        self._pending = step

    def discard_decision(self) -> None:
        if self._pending is None or self.memory.revision != self._snapshot.revision:
            raise RuntimeError("Only an uncommitted staged decision can be discarded")
        self._pending = None

    def append_observation(self, result: Observation) -> None:
        if self._pending is None:
            raise RuntimeError("No staged decision")
        state = self.memory.state
        if len(state.trajectory) != len(self._snapshot.trajectory) + 1:
            raise RuntimeError("Expected exactly one committed step")
        step = state.trajectory[-1]
        if (
            self._pending != step.action
            or self.memory.observation(step.observation_id) != result
        ):
            raise ValueError("Decision or observation does not match the committed step")
        self._pending = None
        self._sync()

    def _sync(self) -> None:
        if self._pending:
            raise RuntimeError("Waiting for the staged decision's observation")
        if self.memory.revision == self._snapshot.revision:
            return
        state = self.memory.state
        if state.pending:
            raise RuntimeError("Waiting for the pending action to finish")
        additions = Conversation((), self._view.count)
        sources_visible = []
        for step in state.trajectory[len(self._snapshot.trajectory) :]:
            action = decision(step.action)
            used = self._view.tokens + additions.tokens + additions.cost(action)
            limit = self.policy.observation_limit(used)
            result = observation(
                additions, step, self.memory.observation(step.observation_id), limit
            )
            if isinstance(step.action.action, WebSearch | DocumentAction):
                sources_visible.append(not json.loads(result.content).get("truncated", True))
            additions.append(action, result)
        delta = changes(
            self._snapshot,
            state,
            compact_sources=bool(sources_visible) and all(sources_visible),
        )
        if (
            delta["updated"]
            or delta["unavailable"]
            or state.session_generation != self._snapshot.session_generation
        ):
            additions.append(data("memory_delta", **delta))
        self._view.extend(additions)
        self._snapshot = state

    def _rebuild(self, state: WorkingMemory) -> None:
        self._view, self.summary = reconstruct(self._view, self.memory, state, self.policy)
        self._snapshot = state
        self._compacted_revision = state.revision
        self.compactions += 1

    def token_usage(self) -> int:
        self._sync()
        return self._view.tokens

    def needs_compaction(self) -> bool:
        pressure = self.policy.pressure(self.token_usage())
        return pressure in (Pressure.COMPACT, Pressure.HARD) and (
            self._snapshot.revision != self._compacted_revision
        )

    async def compact(self, state: WorkingMemory | None = None) -> None:
        current = self.memory.state
        if state is not None and state != current:
            raise ValueError("Cannot compact a different run or stale snapshot")
        if current.pending or self._pending:
            raise RuntimeError("Cannot compact an incomplete turn")
        self._rebuild(current)

    def get_context(self) -> ModelContext:
        if self.needs_compaction():
            self._rebuild(self._snapshot)
        return ModelContext(
            messages=tuple(self._view.messages),
            input_tokens=self._view.tokens,
            pressure=self.policy.pressure(self._view.tokens),
            compactions=self.compactions,
        )

    def execute_recall(
        self, step: AgentStep, *, input_tokens: int = 0, output_tokens: int = 0
    ) -> Observation:
        if not isinstance(step.action, RecallMemory):
            raise TypeError("Expected a recall_memory action")
        if min(input_tokens, output_tokens) < 0:
            raise ValueError("Token counts cannot be negative")
        if self._pending and self._pending != step:
            raise ValueError("Recall does not match the staged decision")
        if self._pending is None:
            self._sync()
        number = self.memory.begin(step)
        try:
            payload = retrieve(self.memory, step.action)
            result = self._page(step, payload, step.action.offset)
        except ValueError as exc:
            result = Observation(status="rejected", content=str(exc))
        self.memory.record(
            number, result, input_tokens=input_tokens, output_tokens=output_tokens
        )
        if self._pending:
            self.append_observation(result)
        else:
            self._sync()
        return result

    def _room(self, step: AgentStep) -> int:
        used = self._view.tokens + self._view.cost(decision(step))
        room = self.policy.observation_limit(used)
        if self.policy.pressure(used + room) in (Pressure.COMPACT, Pressure.HARD):
            # Compaction would clip a larger result.
            room = self.policy.observation_limit(self.policy.capacity)
        return room

    def fits_observation(self, step: AgentStep, content: str) -> bool:
        """Tell a tool whether a successful result will reach the model unshortened."""
        state = self.memory.state
        message = data(
            "observation",
            id=f"obs-{len(state.trajectory) + 1}",
            generation=state.session_generation,
            status="success",
            content=content,
            truncated=False,
            artifact_ids=(),
        )
        return self._view.cost(message) <= self._room(step)

    def _page(self, step: AgentStep, text: str, offset: int) -> Observation:
        if offset >= len(text):
            raise ValueError("Recall offset outside the record")
        state = self.memory.state
        number = len(state.trajectory) + 1
        required, _ = checkpoint(state, number)
        remaining = self.policy.hard_limit - self._view.cost(*self._view.prefix, required)
        action = compact_action(self._view, step, number, remaining)
        limit = min(self._room(step), remaining - self._view.cost(action))

        def fits(content: str, truncated: bool) -> bool:
            message = data(
                "observation",
                id=f"obs-{number}",
                generation=state.session_generation,
                status="success",
                content=content,
                truncated=truncated,
                artifact_ids=(),
            )
            return self._view.cost(message) <= limit

        if offset == 0 and len(text) <= limit * 8 and fits(text, False):
            return Observation(status="success", content=text)
        low, high = offset + 1, min(len(text), offset + limit * 8)
        best = None
        while low <= high:
            end = (low + high) // 2
            content = encode(
                {
                    "offset": offset,
                    "fragment": text[offset:end],
                    "next_offset": end if end < len(text) else None,
                }
            )
            if fits(content, True):
                best = content
                low = end + 1
            else:
                high = end - 1
        if best is None:
            raise ContextBudgetError("Observation limit too small for a recall page")
        return Observation(status="success", content=best, truncated=True)
