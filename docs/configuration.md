# Configuration

The web server reads its settings from environment variables. How you set them depends on how you run it.

**Locally**, export them before you start the server:

```sh
export SCIAGENT_MAX_MODEL_CALLS=40
uv run python -m src.server
```

**With Docker**, add them to `docker/.env` and apply the change:

```sh
docker compose -f docker/compose.yaml up -d
```

Changes affect new runs. If you resume a run after a crash, lower limits apply to it but higher ones don't, except for the two marked with an asterisk.

## The basics

| Variable | What it's for |
| --- | --- |
| `OPENAI_API_KEY` | Your API key |
| `OPENAI_MODEL` | The model to use. It has to support structured outputs in the Responses API. |
| `SCIAGENT_TOKEN` | A fixed token for signing in, at least 16 characters. Without it, you get a new one on every start. |

## Run limits

A run stops when it reaches any one of these. Leave a variable empty to use the default.

| Variable | Default | What it limits |
| --- | --- | --- |
| `SCIAGENT_MAX_MODEL_CALLS` | 20 | Requests to the model, including retries |
| `SCIAGENT_MAX_TOOL_CALLS` | 16 | Code runs, searches, document reads and claim checks |
| `SCIAGENT_MAX_ITERATIONS` | 30 | Turns of the agent loop |
| `SCIAGENT_MAX_OUTPUT_TOKENS` | 32000 | Tokens the model writes over the whole run |
| `SCIAGENT_MAX_SECONDS` | 600 | Total time |
| `SCIAGENT_MAX_TOKENS_PER_CALL` * | 8192 | Tokens the model writes in one reply |
| `SCIAGENT_MAX_INPUT_TOKENS` * | 32000 | Tokens sent to the model in one request |

These work together. Raising only the model calls won't help much if the run then hits the tool limit or runs out of time. For harder questions, this is a reasonable place to start:

```sh
SCIAGENT_MAX_MODEL_CALLS=40
SCIAGENT_MAX_TOOL_CALLS=32
SCIAGENT_MAX_ITERATIONS=50
SCIAGENT_MAX_OUTPUT_TOKENS=64000
SCIAGENT_MAX_SECONDS=1200
```

If you're not sure what to raise, look at the message on the unfinished answer:

| Message | Raise |
| --- | --- |
| It used all its model calls | `SCIAGENT_MAX_MODEL_CALLS` |
| It used all its tool calls | `SCIAGENT_MAX_TOOL_CALLS` |
| It reached the turn limit | `SCIAGENT_MAX_ITERATIONS` |
| It used its whole token budget | `SCIAGENT_MAX_OUTPUT_TOKENS` |
| It ran out of time | `SCIAGENT_MAX_SECONDS` |
| The research no longer fits in the model's context | `SCIAGENT_MAX_INPUT_TOKENS` |

Higher limits can cost more. Every request sends up to `SCIAGENT_MAX_INPUT_TOKENS`, so the number of model calls and the input size multiply. Keep the input size within what your model accepts.

## Server options

These go on the command line, after `python -m src.server`:

| Option | Default | What it does |
| --- | --- | --- |
| `--port` | 8765 | Port to listen on |
| `--host` | 127.0.0.1 | Address to listen on. The default is only reachable from your own machine. |
| `--data` | `data` | Folder for everything sciagent saves |
| `--max-parallel-runs` | 2 | Runs at the same time across all sessions. Others wait. |
| `--cert`, `--key` | Self-signed | Your own TLS certificate and key |

With Docker, add a `command` to the service in `docker/compose.yaml`. Keep `--host 0.0.0.0`, or the page won't be reachable from outside the container:

```yaml
command: python -m src.server --host 0.0.0.0 --max-parallel-runs 4
```

## Sandbox limits

Each sandbox gets 2 CPUs, 4 GB of memory and 2 GB of temporary disk space, and a single piece of code can run for 60 seconds. There are no environment variables for these yet. You can change the defaults in [src/sandbox/config.py](../src/sandbox/config.py). With Docker, rebuild the server afterwards.

Two parallel runs can use twice that, so check that your machine has room before you raise `--max-parallel-runs`.

## The command line

`main_test.py` doesn't read the `SCIAGENT_*` variables. To change its limits, edit `LIMITS` near the top of [main_test.py](../main_test.py):

```python
LIMITS = Budget(max_model_calls=40, max_tool_calls=32, max_output_tokens=64_000)
```

If you use sciagent as a library, the [loop README](../src/loop/README.md) covers the remaining options.
