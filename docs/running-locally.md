# Running locally

This runs sciagent directly on your machine. Docker is still needed, because the agent's code always runs in a sandbox container.

## What you need

- Linux with Docker running. `docker ps` should work without `sudo`.
- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key, and a model that supports structured outputs in the Responses API

## Install

From the project folder:

```sh
uv sync --locked --extra tokenizer
docker build -t agent-math-sandbox:local src/sandbox/runtime
```

The `tokenizer` extra lets sciagent count tokens exactly. It works without it, but the estimate is cautious, so long runs drop older material from the model's context sooner.

Set your key and model:

```sh
export OPENAI_API_KEY=...
export OPENAI_MODEL=...
```

## Start the web UI

```sh
uv run python -m src.server
```

Open the link it prints, then see [Using the web UI](web-ui.md). Ctrl+C stops the server and also ends any run in progress.

The access token in the link changes on every start. If you'd like to keep the same one, set `SCIAGENT_TOKEN` to something with at least 16 characters.

## Use the command line instead

```sh
uv run python main_test.py --web-search "Find the original BERT paper on arXiv and cite it."
```

Progress goes to stderr and the result goes to stdout as JSON, so you can save it with `> result.json`.

Without a question, `main_test.py` runs a longer example. The agent reads Lamport's paper on logical clocks, tests the Clock Condition on a small set of events, and has its numbers compared with ones calculated separately. It's a good way to see that everything works.

| Option | What it does |
| --- | --- |
| `--web-search` | Lets the agent search and read documents. The built-in example always does. |
| `--strict-verification` | Accepts an answer only if every claim passes a check |
| `--resume RUN_ID` | Continues a run after a crash |
| `--no-stream` | Prints only the final JSON |

## Where things are saved

Everything goes in `data/`: past runs, uploads, plots and the certificate. It can include your questions and files, so treat it as private. The command line and the web UI both store runs there, but the UI only lists its own.

## If something goes wrong

**The sandbox won't start.** Check that `docker ps` works and that `docker images agent-math-sandbox` shows the image. If it doesn't, run the build command again.

**The port is already in use.** Choose another one with `--port 9000`.

**The page says to set `OPENAI_API_KEY` and `OPENAI_MODEL`.** Set them in the same terminal you start the server from, then restart it.

**A container was left behind after a crash.** Find it with `docker ps -a --filter label=org.agent-math.sandbox=1`. If no run is using it, remove it with `docker rm -f`.
