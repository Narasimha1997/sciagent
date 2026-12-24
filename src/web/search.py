from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Protocol

from pydantic import HttpUrl, field_validator

from src.types.memory import Record, Source, Text


class SearchHit(Record):
    title: Text
    url: Text
    excerpt: Text
    provider: Text
    retrieved_at: datetime | None = None

    @property
    def url_key(self) -> str:
        return str(HttpUrl(self.url)).split("#", 1)[0]

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        url = HttpUrl(value)
        if (
            url.username
            or url.password
            or "\\" in value
            or not value.lower().startswith(("https://", "http://"))
            or any(c.isspace() or not c.isprintable() for c in value)
        ):
            raise ValueError("Expected a public HTTP(S) link without credentials")
        return value


class Search(Protocol):
    async def search(self, query: str, limit: int) -> Sequence[SearchHit]: ...


class SearchRateLimited(Exception):
    pass


def collect_sources(
    hits: Sequence[SearchHit], registered: dict[str, Source], limit: int
) -> tuple[list[dict[str, str]], list[Source]]:
    known = {(s.provider, s.url, s.excerpts): s for s in registered.values() if s.provider}
    seen: set[str] = set()
    snippets = []
    sources: list[Source] = []
    now = datetime.now(UTC)
    for hit in hits:
        key = hit.url_key
        if key in seen:
            continue
        seen.add(key)
        source = known.get((hit.provider, hit.url, (hit.excerpt,)))
        if source is None:
            source = Source(
                id=f"S{len(registered) + len(sources) + 1}",
                title=hit.title,
                url=hit.url,
                provider=hit.provider,
                excerpts=(hit.excerpt,),
                retrieved_at=hit.retrieved_at or now,
            )
            sources.append(source)
        snippets.append(
            {
                "id": source.id,
                "provider": hit.provider,
                "title": source.title,
                "url": source.url,
                "snippet": hit.excerpt,
            }
        )
        if len(snippets) >= limit:
            break
    return snippets, sources
