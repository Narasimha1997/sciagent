# Web server

A local web interface for the agent, served over HTTP/2.

```sh
uv sync --locked
export OPENAI_API_KEY=... OPENAI_MODEL=...
uv run python -m src.server
```

Open the link printed in the terminal. It contains the access token. The certificate is self-signed, so the browser warns the first time. Build the [sandbox image](../sandbox/README.md) first if you want to run code.

To run it in a container, see [Running with Docker](../../docs/docker.md). Run limits such as the number of model calls are covered in [Configuration](../../docs/configuration.md).

| Option | Default | Purpose |
| --- | --- | --- |
| `--host`, `--port` | `127.0.0.1`, `8765` | Listening address |
| `--data` | `data` | Databases, uploads, artifacts and the certificate |
| `--cert`, `--key` | Self-signed | Your own TLS certificate |
| `--max-parallel-runs` | `2` | Further runs wait in a queue |
| `SCIAGENT_TOKEN` (environment) | New on every start | A fixed access token of at least 16 characters |

Browsers use HTTP/2 only over TLS, so there is no plain HTTP mode. Clients without HTTP/2 get HTTP/1.1. The sidebar shows which one is in use.

## Sessions

- **Sign-in:** the token is exchanged for a `Secure`, `HttpOnly`, `SameSite=Strict` cookie that lasts 7 days and survives restarts. Only its hash is stored. Everyone who signs in shares the same sessions. This is a single-user server, not a public multi-user service.
- **Research sessions:** each holds questions, answers and files. One question runs at a time per session. With "Use earlier answers", the agent gets the last three questions and answers, shortened to 1,500 characters each. It does not get their evidence or sandbox variables.
- **Deleting** a session stops its run and removes its questions, uploads, artifacts and run history.

## Files

Files belong to a session and are available to later questions as `inputs/<name>`. PNG, PDF, NPY, CSV, TXT, JSON, MD and PY are accepted, up to 20 MB each, 32 files and 50 MB per session. The content must match the extension.

## Stopping and recovery

- **Stop** ends a run for good. Stopping the server does the same to active runs.
- After a crash, unfinished runs show **Resume**. The time in between counts toward the run's time limit.
- A crash can leave a sandbox container behind. List them with `docker ps -a --filter label=org.agent-math.sandbox=1`.

## API

Send JSON, except for uploads. Errors look like `{"error": "message"}`.

| Request | Purpose |
| --- | --- |
| `POST /api/login` `{token}`, `POST /api/logout` | Sign in and out |
| `GET /api/info` | Model name, readiness and upload limits |
| `GET`, `POST /api/sessions` | List or create sessions |
| `GET`, `PATCH {title}`, `DELETE /api/sessions/{id}` | Read, rename or delete a session |
| `PUT`, `GET`, `DELETE /api/sessions/{id}/files/{name}` | Upload (raw body), download or remove a file |
| `POST /api/sessions/{id}/runs` | Start a run: `{question, web_search, strict, history}` |
| `GET /api/runs/{id}/events` | Live events (Server-Sent Events) |
| `GET /api/runs/{id}/history` | Stored events as JSON |
| `POST /api/runs/{id}/stop`, `/resume` | Stop or resume a run |
| `GET /api/runs/{id}/artifacts/{artifact}` | View a plot or download a file (`?download`) |

```sh
curl -k --http2 -c cookies -H 'Content-Type: application/json' \
  -d "{\"token\":\"$SCIAGENT_TOKEN\"}" https://localhost:8765/api/login
curl -k --http2 -b cookies -T data.csv https://localhost:8765/api/sessions/$SESSION/files/data.csv
curl -k --http2 -b cookies -N https://localhost:8765/api/runs/$RUN/events
```

The event stream sends `start`, `thinking`, `draft`, `action`, `result`, `notice`, `finished`, `interrupted` and `end`. Close the connection on `end`. Events are stored, so a client that reconnects with `Last-Event-ID` (browsers do this automatically) misses nothing except `draft`, the text of the step being written.
