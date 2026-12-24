import asyncio
import json
import socket
import sqlite3
from contextlib import asynccontextmanager

import httpx
import pytest
from hypercorn.asyncio import serve
from hypercorn.config import Config
from test_loop import Backend, Script, answer, code

from src.sandbox import SandboxManager
from src.server import Settings, create_app
from src.server.store import ServerStore
from src.server.tls import self_signed

TOKEN = "test-access-token-123"


class Hanging:
    """Block on every model call until the run is stopped."""

    def __init__(self):
        self.called = asyncio.Event()

    async def decide(self, context, *, max_output_tokens):
        self.called.set()
        await asyncio.Event().wait()


def settings(path, model):
    def factory(memory, config):
        return SandboxManager(
            memory.state.run_id, config, memory=memory, backend_factory=lambda *args: Backend()
        )

    return Settings(data=path, model=model, model_name="scripted", search=None, factory=factory)


@asynccontextmanager
async def serving(path, model=None, *, sign_in=True, app=None):
    """Run the real server on a free port and connect over TLS."""
    app = app or create_app(settings(path, model), TOKEN)
    cert, key = self_signed(path / "tls", "127.0.0.1")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = Config()
    config.bind = [f"127.0.0.1:{port}"]
    config.certfile, config.keyfile = str(cert), str(key)
    config.alpn_protocols = ["h2", "http/1.1"]
    config.errorlog = None
    stop = asyncio.Event()

    async def shutdown():
        await stop.wait()
        app.state.manager.release_streams()

    server = asyncio.create_task(serve(app, config, shutdown_trigger=shutdown))
    try:
        async with httpx.AsyncClient(
            http2=True, verify=False, base_url=f"https://127.0.0.1:{port}", timeout=10
        ) as client:
            for _ in range(100):
                try:
                    await client.get("/")
                    break
                except httpx.ConnectError:
                    await asyncio.sleep(0.02)
            if sign_in:
                assert (
                    await client.post("/api/login", json={"token": TOKEN})
                ).status_code == 200
            client.app = app
            yield client
    finally:
        stop.set()
        await asyncio.wait_for(server, 10)


async def new_session(client):
    return (await client.post("/api/sessions")).json()["id"]


async def ask(client, session, question="What is 2+2?", **options):
    response = await client.post(
        f"/api/sessions/{session}/runs", json={"question": question, **options}
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


async def read_events(client, run, *, until="end", **kwargs):
    found, item = [], {}
    async with client.stream("GET", f"/api/runs/{run}/events", **kwargs) as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        async for line in response.aiter_lines():
            if line:
                name, _, value = line.partition(": ")
                item[name] = value
            elif item:
                if "event" in item:
                    found.append((item.get("id"), item["event"], json.loads(item["data"])))
                    if item["event"] == until:
                        break
                item = {}
    return found


def test_http2_sign_in_and_security_headers(tmp_path):
    async def check():
        async with serving(tmp_path, sign_in=False) as client:
            page = await client.get("/")
            assert page.http_version == "HTTP/2"
            assert "script-src 'self'" in page.headers["content-security-policy"]
            assert (await client.get("/static/app.js")).status_code == 200
            assert (await client.get("/api/sessions")).status_code == 401
            assert (await client.post("/api/login", json={"token": "wrong"})).status_code == 403
            refused = await client.post(
                "/api/login", json={"token": TOKEN}, headers={"Origin": "https://evil.example"}
            )
            assert refused.status_code == 403
            assert "set-cookie" not in refused.headers
            signed_in = await client.post("/api/login", json={"token": TOKEN})
            cookie = signed_in.headers["set-cookie"].lower()
            assert all(
                word in cookie for word in ("__host-", "secure", "httponly", "samesite=strict")
            )
            assert (await client.get("/api/info")).json()["ready"] is False
            saved = client.cookies["__Host-sciagent"]
            await client.post("/api/logout")
            client.cookies.set("__Host-sciagent", saved, domain="127.0.0.1")
            assert (await client.get("/api/info")).status_code == 401

    asyncio.run(check())


def test_repeated_wrong_tokens_are_limited(tmp_path):
    async def check():
        async with serving(tmp_path, sign_in=False) as client:
            codes = [
                (await client.post("/api/login", json={"token": str(i)})).status_code
                for i in range(11)
            ]
            assert codes == [403] * 10 + [429]

    asyncio.run(check())


def test_http1_clients_still_work(tmp_path):
    async def check():
        async with (
            serving(tmp_path) as client,
            httpx.AsyncClient(verify=False, base_url=client.base_url) as old,
        ):
            assert (await old.get("/")).http_version == "HTTP/1.1"

    asyncio.run(check())


def test_run_streams_live_and_replays_after_a_reconnect(tmp_path):
    async def check():
        script = Script(code(), answer("obs-1"))
        async with serving(tmp_path, script) as client:
            session = await new_session(client)
            run = await ask(client, session)
            events = await read_events(client, run)
            kinds = [kind for _, kind, _ in events if kind != "draft"]
            assert kinds[0] == "start"
            assert kinds[-2:] == ["finished", "end"]
            assert {"thinking", "action", "result"} <= set(kinds)
            output = next(data for _, kind, data in events if kind == "result")
            assert "4" in output["content"]
            assert events[-2][2]["result"]["answer"]["answer"] == "Four"

            stored = [event for event in events if event[0]]
            again = await read_events(client, run, headers={"Last-Event-ID": stored[1][0]})
            assert [e for e in again if e[0]] == stored[2:]
            history = (await client.get(f"/api/runs/{run}/history")).json()
            assert [str(e["sequence"]) for e in history] == [e[0] for e in stored]

            view = (await client.get(f"/api/sessions/{session}")).json()
            assert view["title"] == "What is 2+2?"
            assert view["runs"][0]["status"] == events[-2][2]["status"]

    asyncio.run(check())


def test_follow_up_receives_earlier_answers_only_when_asked(tmp_path):
    async def check():
        script = Script(*[step for _ in range(3) for step in (code(), answer("obs-1"))])
        async with serving(tmp_path, script) as client:
            session = await new_session(client)
            for question, history in (("First?", True), ("Second?", True), ("Third?", False)):
                run = await ask(client, session, question, history=history)
                await read_events(client, run)
            texts = [" ".join(m.content for m in view.messages) for view in script.views]
            assert "Question: First?" in texts[2]
            assert "Question: First?" not in texts[4]

    asyncio.run(check())


def test_upload_limits_and_file_life_cycle(tmp_path):
    async def check():
        async with serving(tmp_path, Script(code(), answer("obs-1"))) as client:
            session = await new_session(client)
            files = f"/api/sessions/{session}/files"
            added = await client.put(f"{files}/data.csv", content=b"x\n1\n")
            assert added.status_code == 201
            assert added.json()[0]["name"] == "data.csv"
            assert (await client.put(f"{files}/run.exe", content=b"MZ")).status_code == 422
            assert (await client.put(f"{files}/fake.png", content=b"no")).status_code == 422
            assert (await client.put(f"{files}/..%2Fx.csv", content=b"1")).status_code in {
                404,
                405,
                422,
            }
            big = await client.put(f"{files}/big.csv", content=b"1" * (20 * 1024 * 1024 + 1))
            assert big.status_code == 413

            got = await client.get(f"{files}/data.csv")
            assert got.content == b"x\n1\n"
            assert got.headers["content-disposition"].startswith("attachment")
            run = await ask(client, session)
            await read_events(client, run)
            shown = (await client.get(f"/api/sessions/{session}")).json()["runs"][0]
            assert [f["name"] for f in shown["files"]] == ["data.csv"]
            assert (await client.delete(f"{files}/data.csv")).json() == []
            assert not list((tmp_path / "uploads" / session).iterdir())
            assert (await client.delete(f"{files}/data.csv")).status_code == 404

    asyncio.run(check())


def test_stop_and_one_run_per_session(tmp_path):
    async def check():
        model = Hanging()
        async with serving(tmp_path, model) as client:
            session = await new_session(client)
            run = await ask(client, session)
            await asyncio.wait_for(model.called.wait(), 5)
            second = await client.post(
                f"/api/sessions/{session}/runs", json={"question": "Another?"}
            )
            assert second.status_code == 409
            assert (await client.post(f"/api/runs/{run}/stop")).status_code == 202
            events = await read_events(client, run)
            assert events[-2][1:2] == ("finished",)
            assert events[-2][2]["status"] == "cancelled"
            assert (await client.post(f"/api/runs/{run}/resume")).status_code == 409

    asyncio.run(check())


def test_rename_and_delete_remove_everything(tmp_path):
    async def check():
        model = Hanging()
        async with serving(tmp_path, model) as client:
            session = await new_session(client)
            url = f"/api/sessions/{session}"
            assert (await client.patch(url, json={"title": " Clocks "})).json()[
                "title"
            ] == "Clocks"
            assert (await client.patch(url, json={"title": " "})).status_code == 422
            await client.put(f"{url}/files/a.txt", content=b"a")
            run = await ask(client, session)
            await asyncio.wait_for(model.called.wait(), 5)
            manager = client.app.state.manager
            run_id = manager.store.run(run)["run_id"]
            assert (await client.delete(url)).status_code == 204
            assert (await client.get(url)).status_code == 404
            assert (await client.get(f"/api/runs/{run}/history")).status_code == 404
            assert not (tmp_path / "uploads" / session).exists()
            assert not (tmp_path / "runs" / run_id).exists()
            with pytest.raises(KeyError):
                manager.memory.load(run_id)

    asyncio.run(check())


def test_crashed_run_is_interrupted_and_resumes(tmp_path):
    async def check():
        first = Hanging()
        async with serving(tmp_path, first) as client:
            session = await new_session(client)
            run = await ask(client, session)
            await asyncio.wait_for(first.called.wait(), 5)
            manager = client.app.state.manager
            # Copy the databases as a killed process would leave them.
            for name in ("runs", "server"):
                target = tmp_path / "after"
                target.mkdir(exist_ok=True)
                with (
                    sqlite3.connect(tmp_path / f"{name}.sqlite3") as source,
                    sqlite3.connect(target / f"{name}.sqlite3") as copy,
                ):
                    source.backup(copy)
            assert manager.store.run(run)["status"] == "running"

        async with serving(tmp_path / "after", Script(code(), answer("obs-1"))) as client:
            shown = (await client.get(f"/api/sessions/{session}")).json()["runs"][0]
            assert shown["status"] == "interrupted"
            events = await read_events(client, run)
            assert [kind for _, kind, _ in events][-2:] == ["interrupted", "end"]
            assert (await client.post(f"/api/runs/{run}/resume")).status_code == 202
            events = await read_events(client, run)
            assert ("start", {"resumed": True}) in [event[1:] for event in events]
            assert events[-2][2]["result"]["answer"]["answer"] == "Four"

    asyncio.run(check())


def test_shutdown_ends_open_streams_and_runs(tmp_path):
    async def check():
        model = Hanging()
        async with serving(tmp_path, model) as client:
            session = await new_session(client)
            run = await ask(client, session)
            await asyncio.wait_for(model.called.wait(), 5)
            await read_events(client, run, until="thinking")
        store = ServerStore(tmp_path / "server.sqlite3")
        assert store.run(run)["status"] == "cancelled"
        store.close()

    asyncio.run(check())


def test_artifacts_are_served_safely(tmp_path):
    png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
        b"\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfe\xa75\x81"
        b"\x84\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    async def check():
        async with serving(tmp_path, Script(code(), answer("obs-1"))) as client:
            session = await new_session(client)
            run = await ask(client, session)
            await read_events(client, run)
            manager = client.app.state.manager

            path = tmp_path / "plot.png"
            path.write_bytes(png)
            manager.artifact = lambda run, key: (path, "plot.png", "image/png")
            shown = await client.get(f"/api/runs/{run}/artifacts/a1")
            assert shown.headers["content-type"] == "image/png"
            assert shown.headers["content-disposition"].startswith("inline")
            saved = await client.get(f"/api/runs/{run}/artifacts/a1?download")
            assert saved.headers["content-disposition"].startswith("attachment")
            manager.artifact = lambda run, key: (path, "x.json", "application/json")
            other = await client.get(f"/api/runs/{run}/artifacts/a1")
            assert other.headers["content-disposition"].startswith("attachment")
            assert other.headers["x-content-type-options"] == "nosniff"

    asyncio.run(check())


def test_certificate_is_reused_and_key_is_private(tmp_path):
    cert, key = self_signed(tmp_path, "127.0.0.1")
    before = cert.read_bytes()
    assert key.stat().st_mode & 0o777 == 0o600
    assert self_signed(tmp_path, "127.0.0.1")[0].read_bytes() == before
    self_signed(tmp_path, "research.example")
    assert cert.read_bytes() != before


def test_limits_come_from_the_environment(tmp_path):
    config = settings(tmp_path, None)
    config.configure(
        {
            "SCIAGENT_MAX_MODEL_CALLS": "40",
            "SCIAGENT_MAX_SECONDS": "1200",
            "SCIAGENT_MAX_INPUT_TOKENS": "64000",
            "SCIAGENT_MAX_TOKENS_PER_CALL": "",
        }
    )
    assert config.limits.max_model_calls == 40
    assert config.limits.max_output_tokens == 32_000
    assert config.sandbox.run_timeout == 1200
    assert config.context.max_input_tokens == 64_000
    assert config.context.reserve_tokens == 3000
    assert config.policy.max_tokens_per_call == 8192
    for value in ("lots", "0", "-3"):
        with pytest.raises(ValueError, match="SCIAGENT_MAX_MODEL_CALLS"):
            config.configure({"SCIAGENT_MAX_MODEL_CALLS": value})


def test_configured_limit_ends_a_run(tmp_path):
    async def check():
        config = settings(tmp_path, Script(code("print(1)"), code("print(2)")))
        config.configure({"SCIAGENT_MAX_MODEL_CALLS": "2"})
        async with serving(tmp_path, app=create_app(config, TOKEN)) as client:
            run = await ask(client, await new_session(client))
            result = (await read_events(client, run))[-2][2]["result"]
            assert result["stop_reason"] == "model_limit"
            assert result["usage"]["model_calls"] == 2

    asyncio.run(check())
