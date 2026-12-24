from collections.abc import Iterator

from src.context.ranking import WORDS, rank
from src.context.renderer import encode
from src.memory import MemoryManager, WorkingMemory
from src.types.actions import RecallMemory
from src.types.memory import Record, Source

MAX_MATCHES = 5


def _text(value: object) -> str:
    if isinstance(value, dict):
        return " ".join(map(_text, value.values()))
    if isinstance(value, list | tuple):
        return " ".join(map(_text, value))
    return value if isinstance(value, str) else ""


def _related(index: dict[str, Record], query: str) -> list[str]:
    """Rank records sharing at least half of the query's distinct words."""
    keys = list(index)
    texts = [_text(record.model_dump(mode="json")) for record in index.values()]
    terms = set(WORDS.findall(query.casefold()))
    matches = [
        keys[i]
        for i in rank(texts, query)
        if 2 * len(terms.intersection(WORDS.findall(texts[i].casefold()))) >= len(terms)
    ]
    return matches[:MAX_MATCHES]


def records(state: WorkingMemory) -> Iterator[tuple[str, Record]]:
    for task in state.plan:
        yield task.id, task
    yield from state.knowledge.items()
    for index, check in enumerate(state.verifications, 1):
        yield f"check-{index}", check
    for failure in state.failures:
        yield failure.id, failure
    yield from state.sources.items()
    for name, item in state.workspace.items():
        if item.available and item.session_generation == state.session_generation:
            yield f"workspace:{name}", item


def changes(
    before: WorkingMemory, after: WorkingMemory, *, compact_sources: bool = False
) -> dict[str, object]:
    old = dict(records(before))
    updated = {}
    for key, value in records(after):
        previous = old.pop(key, None)
        if value != previous:
            if isinstance(value, Source) and (compact_sources or previous):
                updated[key] = value.model_dump(mode="json", exclude={"excerpts"})
            else:
                updated[key] = value.model_dump(mode="json")
    return {
        "generation": after.session_generation,
        "updated": updated,
        "unavailable": list(old),
    }


def retrieve(memory: MemoryManager, request: RecallMemory) -> str:
    state = memory.state
    index = dict(records(state))
    steps = {f"step-{s.step_id}": s for s in state.trajectory}
    observations = {s.observation_id for s in state.trajectory}
    ids = dict.fromkeys(
        key.replace("_", "-", 1) if key.startswith(("obs_", "step_", "check_")) else key
        for key in request.ids
    )
    if not ids and request.query is None:
        raise ValueError("Provide a memory ID or a search query")
    if request.query:
        query = request.query.casefold()
        for key, record in index.items():
            if query in record.model_dump_json().casefold():
                ids[key] = None
        if not ids:
            ids = dict.fromkeys(_related(index, request.query))
    if not ids:
        return "{}"

    result = {}
    stack = list(reversed(ids))
    while stack:
        key = stack.pop()
        if key in result:
            continue
        if key in observations:
            value: Record = memory.observation(key)
        elif key in steps:
            value = steps[key]
        elif key in index:
            value = index[key]
        else:
            raise ValueError(f"Unknown or unavailable memory ID {key}")
        result[key] = value.model_dump(mode="json")
        if key in state.knowledge:
            stack.extend(reversed(state.knowledge[key].depends_on))
    return encode(result)
