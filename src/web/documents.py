import math
import re
from collections import Counter
from dataclasses import dataclass
from time import monotonic

from src.context.renderer import encode
from src.memory import MemoryManager
from src.types.actions import DocumentAction, ReadPDF, SearchDocument, WebFetch
from src.types.memory import Document, PassageLocation, Source
from src.types.observations import Observation
from src.web.reader import DocumentError, DocumentReader, arxiv_pdf

PASSAGE_SIZE = 880
OVERLAP = 140
RESULT_COUNT = 2
WORDS = re.compile(r"[^\W_]+")


@dataclass(frozen=True)
class Passage:
    location: PassageLocation
    text: str


def _passages(document: Document, page: int | None) -> list[Passage]:
    passages = []
    for number, text in enumerate(document.pages, 1):
        if page is not None and number != page:
            continue
        start = 0
        index = 1
        while start < len(text):
            end = min(start + PASSAGE_SIZE, len(text))
            if end < len(text):
                boundary = text.rfind(" ", end - OVERLAP, end)
                if boundary > start:
                    end = boundary
            location = PassageLocation(
                source_id=document.source_id,
                page=number if document.format == "pdf" else None,
                passage=index,
            )
            passages.append(Passage(location, text[start:end].strip()))
            if end == len(text):
                break
            start = end - OVERLAP
            index += 1
    return passages


def _rank(passages: list[Passage], query: str) -> list[Passage]:
    terms = set(WORDS.findall(query.casefold()))
    frequencies: Counter[str] = Counter()
    hits = []
    for passage in passages:
        counts = Counter(w for w in WORDS.findall(passage.text.casefold()) if w in terms)
        if counts:
            hits.append((passage, counts))
            frequencies.update(counts.keys())
    weights = {w: math.log(1 + len(passages) / n) for w, n in frequencies.items()}

    def score(hit: tuple[Passage, Counter[str]]) -> float:
        passage, counts = hit
        phrase = query.casefold() in passage.text.casefold()
        return int(phrase) + sum(weights[w] * n / (n + 1) for w, n in counts.items())

    return [p for p, _ in sorted(hits, key=score, reverse=True)]


async def retrieve_document(
    action: DocumentAction, memory: MemoryManager, reader: DocumentReader
) -> tuple[Observation, list[Source], Document | None]:
    start = monotonic()
    sources = memory.state.sources
    source = sources[action.source_id]
    kind = source.provider if source.location else None
    if source.location:
        source = sources[source.location.source_id]
    if isinstance(action, ReadPDF):
        kind = "pdf"
    elif isinstance(action, WebFetch) and not kind and arxiv_pdf(source.url):
        kind = "html"
    document = memory.document(source.id, kind)
    fresh = None
    if document is None:
        if isinstance(action, SearchDocument):
            raise DocumentError("Read this source with web_fetch or read_pdf before searching.")
        document = await reader.fetch(source, pdf=isinstance(action, ReadPDF))
        if kind and document.format != kind:
            raise DocumentError(f"Expected a {kind.upper()} document.")
        fresh = document

    page = action.page if isinstance(action, ReadPDF) else None
    matches = _passages(document, page)
    if action.query:
        matches = _rank(matches, action.query)
    offset = action.offset
    selected = matches[offset : offset + RESULT_COUNT]
    known = {
        s.location: s
        for s in sources.values()
        if s.location and s.provider == document.format and s.location.source_id == source.id
    }
    new_sources: list[Source] = []
    results = []
    for passage in selected:
        evidence = known.get(passage.location)
        if evidence is None:
            evidence = Source(
                id=f"S{len(sources) + len(new_sources) + 1}",
                title=source.title,
                url=document.url,
                provider=document.format,
                retrieved_at=document.retrieved_at,
                location=passage.location,
                excerpts=(passage.text,),
            )
            new_sources.append(evidence)
        results.append(
            {
                "id": evidence.id,
                "page": passage.location.page,
                "passage": passage.location.passage,
                "text": passage.text,
            }
        )
    end = offset + len(results)
    payload = {
        "source_id": source.id,
        "format": document.format,
        "page_count": len(document.pages) if document.format == "pdf" else None,
        "passages": results,
        "next_offset": end if end < len(matches) else None,
    }
    if not results:
        payload["error"] = "No passages here. Check page and offset or try different terms."
    return (
        Observation(
            status="success" if results else "error",
            content=encode(payload),
            duration_ms=int((monotonic() - start) * 1000),
        ),
        new_sources,
        fresh,
    )
