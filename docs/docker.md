# Running with Docker

Here the web server runs in a container too. You need a Linux host with Docker and Compose v2, but not Python or uv.

## Set it up

From the project folder, build the sandbox image and create your settings file:

```sh
docker build -t agent-math-sandbox:local src/sandbox/runtime
cp docker/.env.example docker/.env
```

Open `docker/.env` and fill in:

| Setting | Value |
| --- | --- |
| `OPENAI_API_KEY` | Your API key |
| `OPENAI_MODEL` | A model that supports structured outputs in the Responses API |
| `SCIAGENT_TOKEN` | The token you'll sign in with, at least 16 characters. `openssl rand -hex 24` makes a good one. If it's empty, you get a new token on every start. |
| `DOCKER_GID` | The number printed by `stat -c %g /var/run/docker.sock` |

Git ignores this file, so your key won't end up in a commit.

## Start it

```sh
docker compose -f docker/compose.yaml up -d --build
docker compose -f docker/compose.yaml logs server
```

The log has the link to open. If it isn't there yet, wait a few seconds and look again. Next, see [Using the web UI](web-ui.md).

## Day to day

```sh
docker compose -f docker/compose.yaml logs -f server    # follow the log
docker compose -f docker/compose.yaml up -d --build     # after changing .env or the code
docker compose -f docker/compose.yaml down              # stop
```

Stopping or updating the server ends any run in progress, and those runs can't be resumed. Let them finish first.

Your sessions live in a Docker volume called `sciagent_data`. `down` keeps it, but `down -v` deletes it along with everything you've done. To make a copy, wait until nothing is running and use:

```sh
docker compose -f docker/compose.yaml cp server:/app/data ./backup
```

If you've been running sciagent locally, the container won't see your existing `data/` folder.

## A word on security

The server needs the host's Docker socket so it can start sandboxes. That is as good as root access to your machine. The code the agent writes never gets the socket, but anyone who broke into the server container would.

For that reason the port is only open on `127.0.0.1`. To use sciagent from another computer, go through SSH and open the same link there:

```sh
ssh -L 8765:localhost:8765 user@host
```

## If something goes wrong

**`Set DOCKER_GID in docker/.env`:** the setting is missing. Use the `stat` command from the table above.

**The sandbox can't start, permission denied:** `DOCKER_GID` has the wrong number. It differs between machines.

**The sandbox can't start, image not found:** build `agent-math-sandbox:local` as shown above.

**Port 8765 is already allocated:** another server is using it. Stop that one, or change the first `8765` under `ports` in `docker/compose.yaml` and use the new number in the link.
