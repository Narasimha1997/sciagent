import asyncio
from collections import OrderedDict
from datetime import UTC, datetime
from time import monotonic

from ddgs import DDGS
from ddgs.engines import ENGINES
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
from pydantic import ValidationError

from src.web.search import SearchHit, SearchRateLimited


class DDGSSearch:
    def __init__(
        self, backend: str = "auto", *, timeout: int = 5, retries: int = 1, cache_ttl: int = 300
    ):
        names = [name.strip().lower() for name in backend.split(",")]
        if names != ["auto"] and any(name not in ENGINES["text"] for name in names):
            options = ", ".join(sorted(ENGINES["text"]))
            raise ValueError(f"Choose auto or a comma-separated subset of {options}")
        if timeout <= 0 or retries < 0 or cache_ttl < 0:
            raise ValueError(
                "Expected a positive timeout and nonnegative retries and cache TTL"
            )
        self.backend = ",".join(names)
        self.timeout = timeout
        self.retries = retries
        self.cache_ttl = cache_ttl
        self._cache: OrderedDict[tuple[str, int], tuple[float, tuple[SearchHit, ...]]] = (
            OrderedDict()
        )

    async def search(self, query: str, limit: int = 5) -> tuple[SearchHit, ...]:
        query = query.strip()
        if not query or len(query) > 2048:
            raise ValueError("Expected a search query of 1 to 2048 characters")
        if limit <= 0:
            return ()
        key = (query, limit)
        cached = self._cache.get(key)
        if cached and monotonic() - cached[0] < self.cache_ttl:
            self._cache.move_to_end(key)
            return cached[1]

        for attempt in range(self.retries + 1):
            try:
                hits = await asyncio.to_thread(self._lookup, query, limit)
                break
            except RatelimitException:
                raise SearchRateLimited from None
            except DDGSException as exc:
                if str(exc) == "No results found.":
                    return ()
                if attempt == self.retries:
                    if isinstance(exc, TimeoutException):
                        raise TimeoutError("Search timed out") from None
                    raise
                await asyncio.sleep(0.5 * 2**attempt)

        if hits and self.cache_ttl:
            self._cache[key] = (monotonic(), hits)
            self._cache.move_to_end(key)
            if len(self._cache) > 32:
                self._cache.popitem(last=False)
        return hits

    def _lookup(self, query: str, limit: int) -> tuple[SearchHit, ...]:
        rows = DDGS(timeout=self.timeout).text(query, backend=self.backend, max_results=limit)
        now = datetime.now(UTC)
        hits = []
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                hit = SearchHit.model_validate(
                    {
                        "title": row.get("title"),
                        "url": row.get("href"),
                        "excerpt": row.get("body"),
                        "provider": "ddgs",
                        "retrieved_at": now,
                    }
                )
            except ValidationError:
                continue
            key = hit.url_key
            if key in seen:
                continue
            seen.add(key)
            hits.append(hit)
            if len(hits) == limit:
                break
        return tuple(hits)
