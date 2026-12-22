import json
from collections.abc import Callable, Iterable, Iterator

from src.memory.compact import observation_views
from src.memory.working import MemoryManager, WorkingMemory
from src.types.memory import KnowledgeEntry, Record


def _bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def _knowledge_order(
    state: WorkingMemory, requested: tuple[str, ...]
) -> Iterator[KnowledgeEntry]:
    active = state.active_subtask
    recent = list(reversed(state.knowledge.values()))
    focus = [item.id for item in recent if active and item.subtask_id == active.id]
    unresolved = [
        item.id
        for item in recent
        if item.status == "disputed"
        or (item.kind == "hypothesis" and item.status == "unverified")
    ]
    seen = set()
    for key in (*requested, *focus, *unresolved, *reversed(state.knowledge)):
        stack = [key]
        while stack:
            ref = stack.pop()
            if ref in seen or ref not in state.knowledge:
                continue
            seen.add(ref)
            item = state.knowledge[ref]
            yield item
            stack.extend(reversed(item.depends_on))


class ContextBuilder:
    """Render a bounded memory view. Supply the model tokenizer for exact token counts."""

    def __init__(self, count_tokens: Callable[[str], int] = _bytes):
        self.count_tokens = count_tokens

    def build(
        self,
        memory: MemoryManager,
        max_tokens: int,
        *,
        references: Iterable[str] = (),
        recent_steps: int = 5,
    ) -> str:
        if recent_steps < 0:
            raise ValueError("recent_steps cannot be negative")
        state = memory.state
        requested = tuple(references)
        steps = {step.observation_id: step for step in state.trajectory}
        records = {
            **{task.id: task for task in state.plan},
            **state.knowledge,
            **state.sources,
            **{failure.id: failure for failure in state.failures},
            **{f"step-{step.step_id}": step for step in state.trajectory},
        }
        context = json.dumps({"session_generation": state.session_generation})
        included: set[str] = set()

        def add(key: str, record: Record, required: bool = False) -> bool:
            nonlocal context
            if key in included:
                return True
            line = json.dumps(
                {key: record.model_dump(mode="json")}, ensure_ascii=False, separators=(",", ":")
            )
            candidate = f"{context}\n{line}"
            if self.count_tokens(candidate) > max_tokens:
                if required:
                    raise ValueError(f"Insufficient context budget for {key}")
                return False
            context = candidate
            included.add(key)
            return True

        def recall(ref: str, required: bool = False) -> None:
            if ref in included:
                return
            if ref in steps:
                add(ref, memory.observation(ref), required)
            elif ref in records:
                add(ref, records[ref], required)
            else:
                raise KeyError(ref)

        add("task", state.task, required=True)
        if state.active_subtask:
            recall(state.active_subtask.id, required=True)
        for ref in requested:
            recall(ref, required=True)

        ordered = list(_knowledge_order(state, requested))
        for entry in ordered:
            if entry.status in {"refuted", "disputed"} or entry.kind == "assumption":
                add(entry.id, entry)

        for step in reversed(state.trajectory[-recent_steps:] if recent_steps else ()):
            obs_id = step.observation_id
            if obs_id not in included:
                for view in observation_views(memory.observation(obs_id)):
                    if add(obs_id, view):
                        break
            add(f"step-{step.step_id}", step)

        for item in ordered:
            add(item.id, item)
        for failure in reversed(state.failures):
            add(failure.id, failure)
        for task in state.plan:
            add(task.id, task)
        for name, workspace_item in state.workspace.items():
            if workspace_item.available:
                add(f"workspace:{name}", workspace_item)
        for number, check in reversed(list(enumerate(state.verifications, start=1))):
            if check.knowledge_id in included:
                add(f"check-{number}", check)
        for entry in ordered:
            if entry.id in included:
                for ref in entry.evidence_ids:
                    if ref in state.sources:
                        add(ref, state.sources[ref])
        for source in reversed(state.sources.values()):
            add(source.id, source)
        return context
