"""Serve the research agent and its web interface over HTTP/2."""

import argparse
import asyncio
import os
import signal
import sys
from ipaddress import ip_address
from pathlib import Path
from secrets import token_urlsafe

from hypercorn.asyncio import serve
from hypercorn.config import Config
from openai import AsyncOpenAI

from src.context import token_counter
from src.loop import OpenAIModel
from src.server.app import create_app
from src.server.runs import Settings
from src.server.tls import self_signed


def _loopback(host: str) -> bool:
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


async def run(args: argparse.Namespace, settings: Settings, token: str) -> None:
    client = None
    name = os.environ.get("OPENAI_MODEL")
    if name and os.environ.get("OPENAI_API_KEY"):
        client = AsyncOpenAI()
        settings.model = OpenAIModel(client, name)
        settings.model_name = name
        settings.count_tokens = token_counter(name)
    else:
        print("Set OPENAI_API_KEY and OPENAI_MODEL to run questions.", file=sys.stderr)

    cert, key = (
        (args.cert, args.key) if args.cert else self_signed(args.data / "tls", args.host)
    )
    config = Config()
    host = f"[{args.host}]" if ":" in args.host else args.host
    config.bind = [f"{host}:{args.port}"]
    config.certfile, config.keyfile = str(cert), str(key)
    config.alpn_protocols = ["h2", "http/1.1"]

    app = create_app(settings, token)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for item in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(item, stop.set)

    async def shutdown() -> None:
        await stop.wait()
        app.state.manager.release_streams()

    shown = "localhost" if _loopback(args.host) or args.host in {"0.0.0.0", "::"} else host
    # Browsers never send the part after #, so the token stays out of request logs.
    print(f"Open https://{shown}:{args.port}/#token={token}", file=sys.stderr)
    if not args.cert:
        print("The certificate is self-signed, so the browser will warn once.", file=sys.stderr)
    if not _loopback(args.host):
        print("Warning: anyone who can reach this port can try to sign in.", file=sys.stderr)
    try:
        await serve(app, config, shutdown_trigger=shutdown)  # type: ignore[arg-type]
    finally:
        if client:
            await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m src.server", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data", type=Path, default=Path("data"), help="Storage directory")
    parser.add_argument("--cert", type=Path, help="TLS certificate (default: self-signed)")
    parser.add_argument("--key", type=Path, help="TLS private key")
    parser.add_argument("--max-parallel-runs", type=int, default=2)
    args = parser.parse_args()
    if bool(args.cert) != bool(args.key):
        parser.error("--cert and --key must be used together")
    if args.max_parallel_runs < 1:
        parser.error("--max-parallel-runs must be at least 1")
    token = os.environ.get("SCIAGENT_TOKEN") or token_urlsafe(24)
    if len(token) < 16:
        parser.error("SCIAGENT_TOKEN needs at least 16 characters")
    settings = Settings(data=args.data, max_parallel_runs=args.max_parallel_runs)
    try:
        settings.configure(os.environ)
    except ValueError as exc:
        parser.error(str(exc))
    asyncio.run(run(args, settings, token))


if __name__ == "__main__":
    main()
