# sciagent

sciagent is a CodeAct agent for mathematical research and scientific computing. It runs Python and SageMath in a persistent `llm-sandbox` session, reads papers, and keeps its research history in SQLite.

The [verifier](src/verif/README.md) checks arithmetic, polynomial identities, printed results and source quotations. Use `--strict-verification` to require passing checks for every submitted claim. Formal proof checking is still planned.

## Try it

You'll need Python 3.11+, uv, and Docker running locally on Linux. Set `OPENAI_API_KEY` and `OPENAI_MODEL` for a model that supports structured output through the Responses API.

```sh
uv sync --locked
docker build -t agent-math-sandbox:local src/sandbox/runtime
uv run python main_test.py
```

The [example](main_test.py) uses [DDGS](src/web/README.md) to find Lamport's [Time, Clocks, and the Ordering of Events in a Distributed System](https://lamport.azurewebsites.net/pubs/time-clocks.pdf), reads the paper and tests the clock condition on a small recorded execution in the sandbox. The example covers search, PDF reading, recall, input files, a plot, subtasks and claim checks. The host calculates the expected values separately and rejects a wrong answer. At the end, a checklist on stderr shows which features the run used.

To continue a run after a crash or a killed process, use `uv run python main_test.py --resume RUN_ID`. Stopping with Ctrl+C ends the run, so resuming it only prints the saved result.

For your own question, add `--web-search` to enable search and document retrieval. For code execution, build the [SageMath sandbox](src/sandbox/README.md) first.

```sh
uv run python main_test.py --web-search "Find the original BERT paper on arXiv and cite it."
```

## Web interface

```sh
uv run python -m src.server
```

Open the link it prints. The [web server](src/server/README.md) uses HTTP/2 and offers research sessions, file uploads and live progress.

## Console output

Progress goes to stderr and the final JSON goes to stdout. See the [loop guide](src/loop/README.md) for budgets, recovery, and console options.
