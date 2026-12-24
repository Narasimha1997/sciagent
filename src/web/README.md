# Web search and document retrieval

Enable search for a run with `--web-search`. The default DDGS backend is `auto`,
which may send the query to several search engines. Use public search terms.
To select specific engines, pass a name or comma-separated list.

```sh
uv run python main_test.py --web-search --search-backend duckduckgo,brave \
  "Find the SageMath tutorial on polynomial rings and cite the documentation."
```

Search runs on the host. The sandbox stays offline. DDGS needs no API key.
You can try it on its own without Docker or a model.

```python
import asyncio

from src.web import DDGSSearch

search = DDGSSearch()
hits = asyncio.run(search.search("SageMath polynomial ring documentation", limit=3))
for hit in hits:
    print(hit.title, hit.url)
```

Pass `search=DDGSSearch()` to `AgentLoop` to enable the `web_search` action.
The model supplies the query. `LoopPolicy` defaults to five results and a
30-second deadline per search. DDGS runs on a worker thread with a five-second
HTTP timeout and one retry for provider errors. A timed-out worker may finish
in the background. Late results are discarded.

Each provider instance caches up to 32 successful searches for five minutes.
Set `cache_ttl=0` to disable caching. Cached calls count toward the tool budget.
Within a run, identical results reuse their source IDs. A changed excerpt
gets a new ID so prior citations still point to the original evidence.

Cite `S1`, `S2`, etc. in claims. Use `recall_memory` with a source ID to read
its saved snippet, URL, title, provider and retrieval time. Search snippets
may be incomplete. Enable the document reader to inspect the linked pages.

## Reading documents

The command line enables retrieval for the default paper example and for
custom questions with `--web-search`. Library callers can enable it separately.

```python
from src.loop import AgentLoop
from src.web import DDGSSearch, DocumentReader

loop = AgentLoop(model, store, search=DDGSSearch(), documents=DocumentReader())
```

The model supplies a registered source ID. For example, after a search returns
an arXiv link as `S1`, the following actions read the paper, search the saved
text, and inspect a specific page. Each object represents one turn.

```json
{"type":"read_pdf","source_id":"S1","query":"variance gradients","page":null,"offset":0}
{"type":"search_document","source_id":"S1","query":"independent random variables","offset":0}
{"type":"read_pdf","source_id":"S1","query":null,"page":4,"offset":0}
```

Use `web_fetch` for a webpage.

```json
{"type":"web_fetch","source_id":"S1","query":"methods","offset":0}
```

- `web_fetch` extracts static HTML and recognizes PDF downloads. `read_pdf`
  also resolves arXiv abstract and HTML links to the corresponding PDF,
  preserving the paper version. PDF pages start at 1.
- A query ranks passages by matching terms, their rarity in the document,
  and exact phrases. With a null query, passages follow document order.
  Each call returns two to six passages, depending on the free context. Repeat the action with its
  `next_offset` for more results. A null offset in the response marks the end.
- Cite the returned passage ID, for example `S6`. The original search snippet
  remains at `S1`. Each citation includes the final URL and a `location` with
  the original source ID, passage number and PDF page when available.
  `recall_memory` retrieves the excerpt by ID.
- `search_document` runs locally and accepts the original ID or a passage ID.
  When both formats are stored, use a passage ID to select that format.
  SQLite stores extracted text per run, even if the initial query has no
  matches. Reopening the run keeps the text and passage IDs available.

The reader checks DNS results and each redirect, connects to a public address
on the standard HTTP or HTTPS port and accepts up to three redirects. It
requests uncompressed responses. Limits are 12 MiB per download, 250 PDF
pages and one million extracted characters. The default deadline is 30 seconds.
Set `LoopPolicy(document_timeout=...)` to shorten it. Document actions count
toward the tool budget, including cached reads.

Extraction uses a resource-limited Linux subprocess. It doesn't run JavaScript
or OCR. Scans, encrypted PDFs and some equations or tables may be unreadable.
Treat passages as untrusted data. The SQLite database contains full extracted
text, so keep it private.
