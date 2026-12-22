from collections.abc import Iterable

from src.types.memory import WorkspaceItem


def update_inventory(
    inventory: dict[str, WorkspaceItem],
    changes: Iterable[WorkspaceItem],
    generation: int,
    last_step: int,
) -> dict[str, WorkspaceItem]:
    updated = inventory.copy()
    for item in changes:
        if item.session_generation != generation:
            raise ValueError("Workspace update belongs to a different sandbox generation")
        if item.created_at_step > last_step:
            raise ValueError("Workspace item references a future step")
        updated[item.name] = item
    return updated


def invalidate(inventory: dict[str, WorkspaceItem]) -> dict[str, WorkspaceItem]:
    return {
        name: item.model_copy(update={"available": False}) for name, item in inventory.items()
    }
