from src.types.memory import WorkspaceItem
from src.types.sandbox import VariableInfo, WorkspaceDelta, WorkspaceSnapshot


class WorkspaceInspector:
    def __init__(self, generation: int):
        self.snapshot = WorkspaceSnapshot(generation=generation)
        self._items: dict[str, WorkspaceItem] = {}

    def update(
        self, items: tuple[VariableInfo, ...], step: int, incomplete: bool
    ) -> tuple[WorkspaceDelta, tuple[WorkspaceItem, ...]]:
        old = {i.name: i for i in self.snapshot.items}
        current = {i.name: i for i in items}
        created = tuple(k for k in current if k not in old)
        deleted = tuple(k for k in old if k not in current) if not incomplete else ()
        modified = []
        changes = []
        for name, info in current.items():
            previous = old.get(name)
            if previous:
                if previous.model_copy(update={"last_updated_step": 0}) == info:
                    current[name] = previous
                    continue
                modified.append(name)
            current[name] = info.model_copy(update={"last_updated_step": step})
            details = [info.type_name]
            if info.shape is not None:
                details.append(f"shape={info.shape}")
            if info.length is not None:
                details.append(f"length={info.length}")
            if info.preview is not None:
                details.append(info.preview)
            item = WorkspaceItem(
                name=name,
                kind=info.kind,
                description=" ".join(details),
                created_at_step=self._items[name].created_at_step
                if name in self._items
                else step,
                session_generation=self.snapshot.generation,
            )
            self._items[name] = item
            changes.append(item)
        for key in deleted:
            changes.append(self._items.pop(key).model_copy(update={"available": False}))
        if incomplete:
            current = {**old, **current}
        self.snapshot = WorkspaceSnapshot(
            generation=self.snapshot.generation,
            items=tuple(current.values()),
            truncated=incomplete,
        )
        delta = WorkspaceDelta(created=created, modified=tuple(modified), deleted=deleted)
        return delta, tuple(changes)
