# sciagent

**Ask a language model a hard maths question and you'll get a confident answer, but you won't know which parts to trust. sciagent is built around that problem. It works more like a careful research assistant: it reads the paper, writes the code, runs it in a sandbox, and then goes back over its own answer to see what holds up. Did that quote really appear in the paper? Did the code really print that number? Each claim it lists comes back marked "Checked", "Partly checked" or "Not checked", along with the passage or code output it cites. You still have to use your own judgement, but you know where to start looking. It's open source, runs on your machine with your OpenAI API key, and lets you watch each step as it happens.**

> **Note: The project is still in alpha and is actively being developed and tested.**

## What it looks like

Here it's asked to find the Bitcoin paper, quote a sentence from it and recompute two of its numbers. You can follow each step as it happens:

![Steps of a run in the web UI: a web search, a PDF read that timed out, a web page read instead, and the Python code that recomputes the attacker's success probability](docs/ss1.png)

The answer comes with its limitations, claims and sources. Each claim shows how far it could be confirmed, and "Partly checked" ones say what was found:

![The finished answer, saying the recomputed values match the paper, followed by its limitations, one claim marked as checked, four marked as partly checked, and two copies of the Bitcoin paper as sources](docs/ss2.png)

## What it does

- Runs code in a Docker sandbox with SageMath and the usual scientific Python packages. The sandbox has no network access, and variables carry over from one step to the next.
- Searches the web, reads web pages and PDFs, and cites the passages it used.
- Works with your own files, such as CSVs, PDFs and NumPy arrays.
- Shows each step live in a web UI, including the code, its output and any plots.
- Saves every run in SQLite, so you can go back to it or resume after a crash.

## Quick start

You'll need Linux, Docker, Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and an OpenAI API key. The model has to support structured outputs in the Responses API.

```sh
git clone https://github.com/Narasimha1997/sciagent.git
cd sciagent
uv sync --locked --extra tokenizer
docker build -t agent-math-sandbox:local src/sandbox/runtime

export OPENAI_API_KEY=...
export OPENAI_MODEL=...
uv run python -m src.server
```

The SageMath image is large, so the first build takes a while. Once the server is up, open the link it prints. Your browser will complain about the self-signed certificate the first time, which is expected.

Would you rather keep it all in containers? See [Running with Docker](docs/docker.md).

## Guides

- [Running locally](docs/running-locally.md), including from the command line
- [Running with Docker](docs/docker.md)
- [Using the web UI](docs/web-ui.md)
- [Configuration](docs/configuration.md): model calls, tokens, time limits and more

## What it can't do

- It doesn't write formal proofs. It can check arithmetic, polynomial identities, printed results and quotations, but a general argument still needs a human reader.
- "Checked" applies to one claim, not to the whole answer. The text around the claims can still be wrong.
- The server is meant for one person on their own machine. Don't put it on the public internet.
- LaTeX shows up as plain text in the UI.

## How it's put together

It's a plain Python loop. On each turn the model picks one action, sciagent runs it, and the result goes back into the model's context.

| Folder | What's in it |
| --- | --- |
| [src/loop](src/loop/README.md) | The agent loop, budgets and recovery |
| [src/context](src/context/README.md) | What the model gets to see on each turn |
| [src/memory](src/memory/README.md) | Saved runs and evidence |
| [src/sandbox](src/sandbox/README.md) | The Docker sandbox |
| [src/verif](src/verif/README.md) | Claim checking |
| [src/web](src/web/README.md) | Search and document reading |
| [src/server](src/server/README.md) | Web server, UI and HTTP API |

You can also use the loop as a library. There's an example in the [loop README](src/loop/README.md).

## Contributing

Bug reports and pull requests are welcome. Before you open a pull request, please run:

```sh
uv run ruff check .
uv run pytest
AGENT_MATH_DOCKER_TESTS=1 uv run pytest    # also runs the tests that need the sandbox image
```

If an answer came out wrong, the question and the steps the agent took are the most useful things to include in an issue. Check them for anything private first.

## License

[MIT](LICENSE)
