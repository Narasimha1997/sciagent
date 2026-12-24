# sciagent

sciagent is an AI agent for maths and scientific computing. Give it a question and it will look up papers, write and run Python or SageMath code, and come back with an answer that shows where each claim came from.

![The sciagent web UI answering a question about the maths behind TCP, with each claim marked as checked or not checked and the paper's pages listed as sources](docs/preview.png)

Language models are good at sounding right. So when sciagent finishes, it tries to check its own claims: does the quote really appear in the paper, did the code really print that number, does the algebra hold? Anything it couldn't check is labelled "Not checked", so you know what to look at yourself.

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
