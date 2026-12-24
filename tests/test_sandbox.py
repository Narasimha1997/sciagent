import asyncio
import json
from threading import Event

import pytest
from pydantic import ValidationError

from src.memory import MemoryStore
from src.sandbox import InputFile, SandboxConfig, SandboxManager, SandboxStatus
from src.sandbox.artifacts import RunFiles, export_name, validate_file
from src.sandbox.backends.base import Cell
from src.sandbox.errors import CleanupError, SandboxError, SandboxStartupError, TransferError
from src.sandbox.execution import bounded_text
from src.types.actions import AgentStep
from src.types.memory import Task
from src.types.sandbox import VariableInfo


class Fake:
    def __init__(self, *args):
        self.closed = Event()
        self.started = Event()
        self.calls = []
        self.files = {}

    def start(self):
        return {"python": "test"}

    def execute(self, code, timeout):
        self.calls.append(code)
        self.started.set()
        if code == "blocked":
            self.closed.wait(5)
        if code == "oom":
            raise MemoryError
        if code == "crashed":
            raise ConnectionError
        items = (
            ()
            if code == "delete"
            else (VariableInfo(name="x", kind="variable", type_name="int", version=code),)
        )
        return Cell(success=True, stdout=code, stderr="", items=items)

    def upload(self, path, data):
        self.files[path] = data

    def download(self, path, limit):
        return self.files[path]

    def close(self):
        self.closed.set()


def sandbox(tmp_path, backend=Fake, memory=None, **kwargs):
    return SandboxManager(
        "run",
        SandboxConfig(storage_root=tmp_path, **kwargs),
        memory=memory,
        backend_factory=backend,
    )


def test_lazy_and_rejected(tmp_path):
    async def exercise():
        box = sandbox(tmp_path, max_code_bytes=3)
        assert box.state.status == SandboxStatus.PENDING
        assert (await box.execute("too big")).status == "rejected"
        assert box.state.generation == 0
        await box.close()
        await box.close()
        with pytest.raises(SandboxError, match="closed"):
            await box.start()

    asyncio.run(exercise())


@pytest.mark.parametrize("truncated", [False, True])
def test_incomplete_inventory_distinguishes_output_clipping(tmp_path, truncated):
    class Incomplete(Fake):
        def execute(self, code, timeout):
            return Cell(
                success=True, stdout="4", stderr="", incomplete=True, truncated=truncated
            )

    async def exercise():
        async with sandbox(tmp_path, backend=Incomplete) as box:
            result = await box.execute("print(4)")
            assert (await box.inspect()).truncated
            assert result.truncated is truncated
            status = "truncated" if truncated else "complete"
            assert f"Captured output is {status}." in result.observation().content
            assert "Workspace listing is partial" in result.observation().content

    asyncio.run(exercise())


def test_serial_execution_memory_and_history(tmp_path):
    async def exercise(run):
        async with sandbox(tmp_path, memory=run) as box:
            decision = AgentStep.model_validate(
                {
                    "action": {"type": "execute_code", "code": "first"},
                    "memory_update": {"new_subtasks": ["measure"]},
                }
            )
            a, b = await asyncio.gather(
                box.execute_step(decision, input_tokens=12),
                box.execute("second"),
            )
            assert a.workspace_delta.created == ("x",)
            assert b.workspace_delta.modified == ("x",)
            assert (await box.inspect()).variables["x"].last_updated_step == 2
            assert run.state.trajectory[0].input_tokens == 12
            assert run.state.plan[0].description == "measure"
            assert (await box.execute("delete")).workspace_delta.deleted == ("x",)
            assert not run.state.workspace["x"].available
            assert box.state.execution_count == 3
            history = [
                json.loads(line)
                for line in (box.files.root / "sandbox.jsonl").read_text().splitlines()
            ]
            assert [entry["code"] for entry in history if entry["event"] == "dispatch"] == [
                "first",
                "second",
                "delete",
            ]

    with MemoryStore() as store:
        asyncio.run(exercise(store.create("run", Task(objective="test"))))


@pytest.mark.parametrize(
    ("command", "status"),
    [("blocked", "timeout"), ("crashed", "lost"), ("oom", "memory_exceeded")],
)
def test_recovery_and_memory(tmp_path, command, status):
    async def exercise(run):
        async with sandbox(tmp_path, memory=run) as box:
            await box.execute("first")
            failed = await box.execute(command, timeout_s=0.05)
            assert failed.status == status
            assert failed.generation == 1
            assert not run.state.workspace["x"].available
            assert run.state.session_generation == 2
            assert not (await box.inspect()).items
            new = await box.execute("replacement")
            assert new.generation == 2 and new.stdout == "replacement"
            assert run.observation("obs-3").content == "replacement"

    with MemoryStore() as store:
        asyncio.run(exercise(store.create("run", Task(objective="test"))))


def test_cancel_and_cleanup(tmp_path):
    backend = Fake()

    async def exercise():
        async with sandbox(tmp_path, backend=lambda *_: backend) as box:
            task = asyncio.create_task(box.execute("blocked"))
            assert await asyncio.to_thread(backend.started.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert backend.closed.is_set()

    asyncio.run(exercise())


def test_startup_failure(tmp_path):
    class Broken(Fake):
        def start(self):
            raise RuntimeError("bad image")

    backend = Broken()
    with pytest.raises(SandboxStartupError, match="bad image"):
        asyncio.run(sandbox(tmp_path, backend=lambda *_: backend).start())
    assert backend.closed.is_set()


def test_cleanup_failure_prevents_reuse(tmp_path):
    class Broken(Fake):
        def close(self):
            raise OSError("daemon disconnected")

    async def exercise():
        box = sandbox(tmp_path, backend=Broken)
        with pytest.raises(CleanupError):
            await box.execute("crashed")
        with pytest.raises(CleanupError):
            await box.execute("new")

    asyncio.run(exercise())


def test_idle_timeout(tmp_path):
    async def exercise():
        box = sandbox(tmp_path, idle_timeout=0.03)
        await box.start()
        await asyncio.sleep(0.15)
        assert box.state.status == SandboxStatus.CLOSED

    asyncio.run(exercise())


def test_bounded_text():
    for size in range(1, 85):
        cfg = SandboxConfig(max_output_bytes=size, max_output_chars=43)
        out, err, cut = bounded_text("⛄" * 100, "err", cfg)
        assert cut and len((out + err).encode()) <= size and len(out + err) <= 43
    with pytest.raises(ValidationError):
        SandboxConfig(network_enabled=True)


@pytest.mark.parametrize(
    "path",
    [
        "/workspace/outputs/../foo.csv",
        "/workspace/plots/../../bar.md",
        "/etc/password.txt",
        "/workspace/outputs/x\\bad.txt",
        "/workspace/outputs/a.pkl",
        "/workspace/outputs/.env",
        "/workspace/outputs/a\x00.txt",
        "/workspace/outputs/subdir/a.csv",
    ],
)
def test_unsafe_paths(path):
    with pytest.raises(TransferError):
        export_name(path)


def test_artifact_limits_persist(tmp_path):
    config = SandboxConfig(storage_root=tmp_path, max_artifacts=1)
    files = RunFiles(config, "run")
    item = files.save("/workspace/outputs/report.csv", b"1,2", "id", 1)
    assert (files.root / item.storage_key).read_bytes() == b"1,2"
    with pytest.raises(TransferError):
        RunFiles(config, "run").save("/workspace/plots/more.csv", b"3", "id2", 2)
    with pytest.raises(TransferError):
        validate_file("wrong.png", b"garbage")
    with pytest.raises(TransferError):
        files.stage(InputFile(filename="../foo.txt", data=b"abc"))


def test_transfer_timeout_retires_worker(tmp_path):
    class BlockedDownload(Fake):
        def download(self, path, limit):
            self.closed.wait(5)
            return b"late result"

    async def exercise():
        backend = BlockedDownload()
        async with sandbox(tmp_path, backend=lambda *_: backend, execution_timeout=0.1) as box:
            await box.start()
            with pytest.raises(TimeoutError):
                await box.download("/workspace/outputs/late.txt")
            assert backend.closed.is_set()
            assert not box.files.artifacts

    asyncio.run(exercise())


def test_total_quota_and_rejected_signatures(tmp_path):
    files = RunFiles(SandboxConfig(storage_root=tmp_path, max_total_artifact_size_mb=1), "x")
    files.save("/workspace/outputs/example.txt", b"a" * (1024**2 - 1), "e1", 1)
    assert files.limit() == 1
    with pytest.raises(TransferError):
        files.save("/workspace/outputs/more.txt", b"ab", "e2", 2)
    with pytest.raises(TransferError):
        validate_file("unsafe.txt", b"\x00binary")


def test_reconcile_filters_owned_inactive_containers(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from src.sandbox.backends.llm_sandbox import OWNER, RUN, SESSION, reconcile

    docker_client = Mock()
    docker_client.containers.list.return_value = [
        SimpleNamespace(id="old", labels={OWNER: "1", SESSION: "session-id", RUN: "old-run"}),
        SimpleNamespace(id="active", labels={OWNER: "1", SESSION: "active-id", RUN: "live"}),
        SimpleNamespace(id="unmanaged", labels={}),
    ]
    remove = Mock()
    monkeypatch.setattr(
        "src.sandbox.backends.llm_sandbox.docker.from_env", lambda **kwargs: docker_client
    )
    monkeypatch.setattr("src.sandbox.backends.llm_sandbox._remove", remove)
    assert reconcile({"live"}) == ["old"]
    remove.assert_called_once_with(docker_client, "old", "session-id")
