from collections.abc import Iterable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, TypedDict

from pydantic import Field, NonNegativeInt, PositiveInt

from src.memory.knowledge import checked_knowledge, link_sources
from src.memory.trajectory import TrajectoryStep
from src.memory.workspace import invalidate, update_inventory
from src.types.actions import AgentStep, Claim, FinalAnswer, VerifyClaim
from src.types.memory import (
    CheckResult,
    Document,
    FailedApproach,
    KnowledgeDraft,
    KnowledgeEntry,
    MemoryUpdate,
    Record,
    Source,
    SubTask,
    Task,
    TaskStatus,
    Text,
    Verification,
    WorkspaceItem,
)
from src.types.observations import Observation

if TYPE_CHECKING:
    from src.memory.store import MemoryStore


class UnknownMemoryReference(ValueError):
    """An update references a subtask or knowledge entry that does not exist."""


class WorkingMemory(Record):
    run_id: Text
    task: Task
    plan: tuple[SubTask, ...] = ()
    knowledge: dict[str, KnowledgeEntry] = Field(default_factory=dict)
    verifications: tuple[Verification, ...] = ()
    failures: tuple[FailedApproach, ...] = ()
    workspace: dict[str, WorkspaceItem] = Field(default_factory=dict)
    sources: dict[str, Source] = Field(default_factory=dict)
    trajectory: tuple[TrajectoryStep, ...] = ()
    session_generation: PositiveInt = 1
    pending: AgentStep | None = None
    revision: NonNegativeInt = 0

    @property
    def active_subtask(self) -> SubTask | None:
        return next((t for t in self.plan if t.status == "in_progress"), None)


def _change_task(
    plan: tuple[SubTask, ...],
    task_id: str,
    status: TaskStatus,
    result_ids: tuple[str, ...] | None = None,
) -> tuple[SubTask, ...]:
    tasks = {t.id: t for t in plan}
    if task_id not in tasks:
        raise UnknownMemoryReference(
            "Unknown subtask. Use bare IDs in completed_subtasks or leave it empty. "
            f"Existing IDs: {', '.join(tasks) or 'none'}."
        )
    task = tasks[task_id]
    if status in {"in_progress", "completed"} and any(
        tasks[ref].status != "completed" for ref in task.dependencies
    ):
        raise ValueError(f"Unfinished dependencies for {task_id}")
    if status == "in_progress" and any(
        t.id != task_id and t.status == "in_progress" for t in plan
    ):
        raise ValueError("Another subtask is already in progress")
    if status != "completed" and any(
        task_id in t.dependencies and t.status in {"completed", "in_progress"} for t in plan
    ):
        raise ValueError(f"Active or completed subtasks depend on {task_id}")
    tasks[task_id] = task.model_copy(
        update={
            "status": status,
            "result_ids": task.result_ids if result_ids is None else result_ids,
        }
    )
    return tuple(tasks.values())


def _start_next(plan: tuple[SubTask, ...], step: int) -> tuple[SubTask, ...]:
    if any(t.status == "in_progress" for t in plan):
        return plan
    done = {t.id for t in plan if t.status == "completed"}
    ready = next(
        (t for t in plan if t.status == "pending" and done.issuperset(t.dependencies)), None
    )
    if ready is None:
        return plan
    started = ready.model_copy(update={"status": "in_progress", "started_at_step": step})
    return tuple(started if t.id == ready.id else t for t in plan)


class _Update(TypedDict):
    plan: tuple[SubTask, ...]
    knowledge: dict[str, KnowledgeEntry]
    sources: dict[str, Source]
    failures: tuple[FailedApproach, ...]
    pending: AgentStep | None


class MemoryManager:
    def __init__(self, store: "MemoryStore", state: WorkingMemory):
        self._store = store
        self._state = state

    @property
    def revision(self) -> int:
        return self._state.revision

    @property
    def state(self) -> WorkingMemory:
        s = self._state
        return s.model_copy(
            update={
                "knowledge": s.knowledge.copy(),
                "sources": s.sources.copy(),
                "workspace": s.workspace.copy(),
            }
        )

    def _commit(
        self,
        *,
        observation: Observation | None = None,
        document: Document | None = None,
        **changes: object,
    ) -> None:
        next_state = self._state.model_copy(
            update={**changes, "revision": self._state.revision + 1}
        )
        self._store._commit(next_state, observation, document)
        self._state = next_state

    def observation(self, observation_id: str) -> Observation:
        return self._store.observation(self._state.run_id, observation_id)

    def document(self, source_id: str, kind: str | None = None) -> Document | None:
        return self._store.document(self._state.run_id, source_id, kind)

    def _validate_evidence(self, ids: Iterable[str]) -> None:
        s = self._state
        known = {step.observation_id: step.action.action.type for step in s.trajectory}
        for ref in ids:
            if known.get(ref) == "recall_memory":
                raise ValueError(
                    f"Unknown evidence {ref}. Replace the recall ID with the original "
                    "source or calculation ID."
                )
            if known.get(ref) in {"verify_claim", "final_answer"}:
                raise ValueError(f"Cite the original evidence instead of review result {ref}.")
            if ref not in s.sources and ref not in known:
                raise ValueError(f"Unknown evidence {ref}")
            if ref in known and self.observation(ref).status != "success":
                raise ValueError(f"Unsuccessful observation {ref} cannot support a claim")

    def add_subtask(self, description: str, dependencies: Iterable[str] = ()) -> SubTask:
        plan = self._state.plan
        task = SubTask(
            id=f"T{len(plan) + 1}", description=description, dependencies=tuple(dependencies)
        )
        if set(task.dependencies) - {t.id for t in plan}:
            raise ValueError("Unknown subtask dependency")
        self._commit(plan=(*plan, task))
        return task

    def set_subtask(
        self, task_id: str, status: TaskStatus, result_ids: Iterable[str] = ()
    ) -> None:
        ids = tuple(result_ids)
        self._validate_evidence(ref for ref in ids if ref not in self._state.knowledge)
        self._commit(plan=_change_task(self._state.plan, task_id, status, ids))

    def apply(self, update: MemoryUpdate) -> None:
        self._commit(**self._prepare(update, None))

    def validate_step(self, decision: AgentStep) -> _Update:
        if isinstance(decision.action, VerifyClaim):
            self._validate_evidence(decision.action.claim.evidence_ids)
        if isinstance(decision.action, FinalAnswer):
            for claim in decision.action.claims:
                self._validate_evidence(claim.evidence_ids)
        return self._prepare(decision.memory_update, decision)

    def begin(self, decision: AgentStep) -> int:
        self._commit(**self.validate_step(decision))
        return len(self._state.trajectory) + 1

    def _results_since(self, step: int) -> tuple[str, ...]:
        """List recent successful tool results that can support a completed subtask."""
        excluded = {"recall_memory", "verify_claim", "final_answer"}
        return tuple(
            s.observation_id
            for s in self._state.trajectory[step:]
            if s.action.action.type not in excluded
            and self.observation(s.observation_id).status == "success"
        )[-5:]

    def _prepare(self, update: MemoryUpdate, pending: AgentStep | None) -> _Update:
        s = self._state
        if s.pending is not None:
            raise ValueError("An action is still pending")
        plan = s.plan
        current = s.active_subtask
        for ref in update.completed_subtasks:
            task = next((t for t in plan if t.id == ref), None)
            results = None
            if task and not task.result_ids and task.status != "completed":
                began = task.started_at_step
                if began is None and current:
                    began = current.started_at_step
                results = self._results_since(began or 0)
            plan = _change_task(plan, ref, "completed", results)
        for description in update.new_subtasks:
            plan = (*plan, SubTask(id=f"T{len(plan) + 1}", description=description))
        if pending is not None:
            plan = _start_next(plan, len(s.trajectory))

        knowledge = s.knowledge.copy()
        sources = s.sources.copy()
        active = s.active_subtask
        hypotheses = (
            KnowledgeDraft(kind="hypothesis", statement=text) for text in update.new_hypotheses
        )
        for draft in (*update.new_knowledge, *hypotheses):
            self._validate_evidence(draft.evidence_ids)
            if set(draft.depends_on) - s.knowledge.keys():
                raise UnknownMemoryReference(
                    "Unknown knowledge dependency. Use earlier K IDs in depends_on or "
                    "leave it empty. Put source and observation IDs in evidence_ids. "
                    f"Existing K IDs: {', '.join(s.knowledge) or 'none'}."
                )
            disputed = any(
                s.knowledge[ref].status in {"refuted", "disputed"} for ref in draft.depends_on
            )
            entry = KnowledgeEntry(
                **draft.model_dump(),
                id=f"K{len(knowledge) + 1}",
                status="disputed" if disputed else "unverified",
                subtask_id=active.id if active else None,
                created_at_step=len(s.trajectory),
            )
            knowledge[entry.id] = entry
            link_sources(sources, entry.id, entry.evidence_ids)

        failures = list(s.failures)
        for failure in update.failed_approaches:
            if any(step > len(s.trajectory) for step in failure.related_step_ids):
                raise ValueError("Unknown failure step")
            failures.append(FailedApproach(id=f"F{len(failures) + 1}", **failure.model_dump()))

        return _Update(
            plan=plan,
            knowledge=knowledge,
            sources=sources,
            failures=tuple(failures),
            pending=pending,
        )

    def record(
        self,
        step_id: int,
        observation: Observation,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        workspace: Iterable[WorkspaceItem] = (),
        session_lost: bool = False,
        sources: Iterable[Source] = (),
        document: Document | None = None,
        checks: Iterable[tuple[Claim, CheckResult]] = (),
    ) -> TrajectoryStep:
        s = self._state
        if s.pending is None:
            raise ValueError("No pending action")
        number = len(s.trajectory) + 1
        if step_id != number:
            raise ValueError("Result does not match the pending step")
        step = TrajectoryStep(
            step_id=number,
            session_generation=s.session_generation,
            action=s.pending,
            observation_id=f"obs-{number}",
            timestamp=datetime.now(UTC),
            duration_ms=observation.duration_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        inventory = update_inventory(s.workspace, workspace, s.session_generation, number)
        registered = s.sources.copy()
        if document is not None and document.source_id not in registered:
            raise ValueError("Unknown document source")
        for source in sources:
            if source.id != f"S{len(registered) + 1}":
                raise ValueError("Unexpected source ID")
            registered[source.id] = source
        knowledge = s.knowledge.copy()
        verifications = s.verifications
        action = s.pending.action
        claims = action.claims if isinstance(action, FinalAnswer) else ()
        if isinstance(action, VerifyClaim):
            claims = (action.claim,)
        for claim, result in checks:
            if claim not in claims:
                raise ValueError("Check does not match the pending claim")
            if not result.evidence_ids or not set(result.evidence_ids).issubset(
                claim.evidence_ids
            ):
                raise ValueError("A check needs original evidence from the claim")
            self._validate_evidence(result.evidence_ids)
            entry = next(
                (
                    k
                    for k in knowledge.values()
                    if k.statement == claim.statement and k.assumptions == claim.assumptions
                ),
                None,
            )
            if entry is None:
                entry = KnowledgeEntry(
                    id=f"K{len(knowledge) + 1}",
                    statement=claim.statement,
                    kind="conclusion",
                    assumptions=claim.assumptions,
                    created_at_step=number,
                    evidence_ids=result.evidence_ids,
                    subtask_id=s.active_subtask.id if s.active_subtask else None,
                )
                knowledge[entry.id] = entry
            check = Verification(
                **result.model_dump(),
                knowledge_id=entry.id,
                statement=entry.statement,
                step_id=number,
                assumptions=claim.assumptions,
            )
            link_sources(registered, entry.id, check.evidence_ids)
            knowledge = checked_knowledge(knowledge, verifications, check)
            verifications = (*verifications, check)
        self._commit(
            knowledge=knowledge,
            verifications=verifications,
            sources=registered,
            pending=None,
            trajectory=(*s.trajectory, step),
            workspace=invalidate(inventory) if session_lost else inventory,
            session_generation=s.session_generation + int(session_lost),
            observation=observation,
            document=document,
        )
        return step

    def add_source(
        self,
        title: str,
        url: str,
        excerpts: Iterable[str] = (),
        *,
        retrieved_at: datetime | None = None,
    ) -> Source:
        sources = self._state.sources
        source = Source(
            id=f"S{len(sources) + 1}",
            title=title,
            url=url,
            retrieved_at=retrieved_at or datetime.now(UTC),
            excerpts=tuple(excerpts),
        )
        self._commit(sources={**sources, source.id: source})
        return source

    def verify(self, check: Verification) -> None:
        s = self._state
        if check.knowledge_id not in s.knowledge:
            raise ValueError(f"Unknown knowledge {check.knowledge_id}")
        if check.outcome != "inconclusive" and not check.evidence_ids:
            raise ValueError("A conclusive check requires evidence")
        self._validate_evidence(check.evidence_ids)
        sources = s.sources.copy()
        link_sources(sources, check.knowledge_id, check.evidence_ids)
        self._commit(
            knowledge=checked_knowledge(s.knowledge, s.verifications, check),
            verifications=(*s.verifications, check),
            sources=sources,
        )

    def reset_workspace(self) -> None:
        s = self._state
        if s.pending is not None:
            raise ValueError("Resolve the pending action before resetting the workspace")
        self._commit(
            session_generation=s.session_generation + 1, workspace=invalidate(s.workspace)
        )
