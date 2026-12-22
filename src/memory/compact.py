from collections.abc import Iterator

from src.types.observations import Observation


def observation_views(observation: Observation) -> Iterator[Observation]:
    text = observation.content
    if len(text) <= 4096:
        yield observation
    for size in (2048, 256, 64):
        if len(text) > 2 * size:
            yield observation.model_copy(
                update={"content": f"{text[:size]}\n…\n{text[-size:]}", "truncated": True}
            )
    yield observation.model_copy(update={"content": "", "truncated": True})
