# Docker deployment

Runs the [web server](../src/server/README.md) in a container on a Linux host. The server uses the host's Docker to start a separate SageMath container for each run that executes code.

## Start

You need Docker with Compose v2. Run these from the repository root:

```sh
docker build -t agent-math-sandbox:local src/sandbox/runtime
cp docker/.env.example docker/.env      # then fill it in
docker compose -f docker/compose.yaml up -d --build
docker compose -f docker/compose.yaml logs server
```

The log contains the link to open. The certificate is self-signed, so the browser warns the first time. The first start also downloads the tokenizer and can take about 15 seconds.

| Setting in `.env` | Value |
| --- | --- |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | Needed to run questions |
| `SCIAGENT_TOKEN` | Access token, at least 16 characters. If empty, it changes on every start |
| `DOCKER_GID` | Output of `stat -c %g /var/run/docker.sock` |

Git ignores `docker/.env`. Don't commit it.

## Update, stop and back up

```sh
docker compose -f docker/compose.yaml up -d --build     # update after a code change
docker compose -f docker/compose.yaml down              # stop and keep the data
docker compose -f docker/compose.yaml cp server:/app/data ./backup    # copy the data out
```

- Updating or stopping ends active runs for good, so wait for them to finish. Do the same before a backup.
- Sessions, uploads and the certificate live in the `sciagent_data` volume. `down -v` deletes them.
- The local `data/` folder is not copied into the container.

## Security

Access to the Docker socket amounts to root on the host. Generated code never gets it, because it runs in the restricted sandbox, but anyone who takes over the server container does. Keep the port on `127.0.0.1` and use an SSH tunnel for remote access:

```sh
ssh -L 8765:localhost:8765 user@host
```

## Problems

| Message | Fix |
| --- | --- |
| `Set DOCKER_GID in docker/.env` | Add the group number shown above |
| The sandbox can't start, permission denied | `DOCKER_GID` doesn't match the socket's group |
| The sandbox can't start, image not found | Build `agent-math-sandbox:local` |
| Port 8765 is already allocated | Stop the other server, or change the first `8765` in `compose.yaml` and in the link |
