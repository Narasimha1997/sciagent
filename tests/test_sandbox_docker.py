import asyncio
import os
from contextlib import closing
from uuid import uuid4

import docker
import pytest

from src.context import ContextManager
from src.memory import MemoryStore
from src.sandbox import InputFile, SandboxConfig, SandboxManager
from src.sandbox.errors import SandboxStartupError, TransferError
from src.types.memory import Task

pytestmark = pytest.mark.skipif(
    os.getenv("AGENT_MATH_DOCKER_TESTS") != "1", reason="requires the built SageMath image"
)


def containers(client, box):
    return client.containers.list(
        all=True, filters={"label": f"org.agent-math.session={box.state.session_id}"}
    )


def test_scientific_run(tmp_path, monkeypatch):
    monkeypatch.setenv("HOST_ONLY_MARKER", uuid4().hex)

    async def exercise(run, client):
        context = ContextManager(run)
        prefix = context.get_context().messages
        config = SandboxConfig(storage_root=tmp_path, max_artifact_size_mb=1, seed=42)
        async with SandboxManager("science", config, memory=run) as box:
            await box.upload(InputFile(filename="demo.csv", data=b"1,2\n"))
            assert not containers(client, box)
            assert await box.start() == 1
            assert box.environment["packages"]["sagemath-standard"] == "10.7"
            (container,) = containers(client, box)
            host = container.attrs["HostConfig"]
            assert host["NetworkMode"] == "none"
            assert host["CapDrop"] == ["ALL"] and not host["Privileged"]
            assert host["ReadonlyRootfs"] and not host["Binds"]
            assert host["Memory"] == 4096 * 1024**2 and host["PidsLimit"] == 128
            assert host["NanoCpus"] == 2_000_000_000
            result = await box.execute("""
from sage.all import PolynomialRing, QQ
ring = PolynomialRing(QQ, "x")
x = ring.gen()
f = x**4 - 5*x**2 + 4
print(f.factor())
""")
            assert result.status == "ok", result
            for factor in ("x - 1", "x + 1", "x - 2", "x + 2"):
                assert factor in result.stdout
            result = await box.execute("""
candidates = [QQ(n) for n in (-2, -1, 1, 2)]
residuals = [f(n) for n in candidates]
print(residuals, len(set(candidates)), f.degree())
assert all(value == 0 for value in residuals)
assert len(set(candidates)) == f.degree() == 4
""")
            assert result.stdout.strip() == "[0, 0, 0, 0] 4 4", result
            assert result.generation == 1 and run.state.workspace["f"].available
            current = context.get_context()
            assert current.messages[: len(prefix)] == prefix
            assert sum(m.role == "assistant" for m in current.messages) == 2
            assert any(result.stdout.strip() in m.content for m in current.messages)
            assert current == context.get_context()
            assert len(run.state.trajectory) == 2
            result = await box.execute("""
import os, socket, numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from z3 import Int, Solver, sat
assert os.getuid() == 1000 and not os.getenv("HOST_ONLY_MARKER")
assert not Path("/var/run/docker.sock").exists()
assert Path("inputs/demo.csv").read_text() == "1,2\\n"
assert socket.socket().connect_ex(("192.0.2.1", 443)) != 0
array = np.array([float(k) for k in candidates])
assert np.allclose(array**4 - 5*array**2 + 4, 0)
solver = Solver()
solver.add(Int("n") == 2)
assert solver.check() == sat
plt.plot(array)
plt.savefig("plots/roots.png")
Path("outputs/private.txt").symlink_to("/etc/passwd")
Path("outputs/too-large.txt").write_bytes(b"x" * 1048577)
Path("outputs/results.csv").write_text("1,2\\n")
print("first" + "a"*80000 + "last")
""")
            assert result.status == "ok", result
            assert (
                result.truncated
                and result.stdout.startswith("first")
                and result.stdout.endswith("last\n")
            )
            names = {a.filename for a in result.artifacts}
            assert {"roots.png", "results.csv"} <= names
            assert len(names) == 3
            assert any("too-large" in msg for msg in result.warnings)
            assert (await box.inspect()).variables["array"].shape == (4,)
            assert run.observation("obs-3").artifact_ids == result.artifact_ids
            plot = next(a for a in result.artifacts if a.filename == "roots.png")
            with pytest.raises(TransferError):
                await box.download("/workspace/outputs/private.txt")
            bad = await box.execute("partial = 123\nraise ValueError('intentional')")
            assert bad.error_type == "ValueError" and bad.warnings and not bad.artifacts
            assert "intentional" in bad.traceback
            assert (await box.execute("print(partial)")).stdout == "123\n"
            assert (await box.execute("if : pass")).error_type == "SyntaxError"
            display = await box.execute("partial + 1")
            assert display.status == "ok" and "124" in display.stdout
            assert await box.reset() == 2
            assert not run.state.workspace["f"].available
            await context.compact()
            assert context.summary.relevant_workspace_items == ()
            assert len(run.state.trajectory) == 7
            assert (await box.execute("print(f)")).error_type == "NameError"
            assert (
                await box.execute("print(open('inputs/demo.csv').read().strip())")
            ).stdout == "1,2\n"
        assert not containers(client, box)
        assert (box.files.root / plot.storage_key).read_bytes().startswith(b"\x89PNG")

    with MemoryStore() as store, closing(docker.from_env()) as client:
        asyncio.run(exercise(store.create("science", Task(objective="Roots")), client))


def test_inventory_skips_sage_names_and_keeps_artifacts(tmp_path):
    async def exercise():
        async with SandboxManager("star", SandboxConfig(storage_root=tmp_path)) as box:
            result = await box.execute(
                "from sage.all import *\nclock = {'a': 1}\nprint(factor(12), matrix([[1]]))"
            )
            assert result.status == "ok" and not result.warnings, result
            assert result.workspace_delta.created == ("clock",)
            result = await box.execute(
                "for i in range(300): globals()[f'v{i}'] = i\n"
                "open('outputs/late.txt', 'w').write('kept')"
            )
            assert [a.filename for a in result.artifacts] == ["late.txt"], result
            assert any("listing is partial" in w for w in result.warnings)

    asyncio.run(exercise())


def test_timeout_cancel_and_isolation(tmp_path):
    async def exercise(client):
        config = SandboxConfig(storage_root=tmp_path)
        async with SandboxManager("a", config) as box, SandboxManager("b", config) as other:
            await asyncio.gather(box.start(), other.start())
            assert (await box.execute("f=1\nopen('data/a', 'w').close()")).status == "ok"
            assert (
                await other.execute(
                    "import os; print('f' in globals(), os.path.exists('data/a'))"
                )
            ).stdout == "False False\n"
            result = await box.execute("import time; time.sleep(30)", timeout_s=1)
            assert result.status == "timeout", result
            assert not containers(client, box)
            task = asyncio.create_task(other.execute("import time; time.sleep(30)"))
            await asyncio.sleep(1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not containers(client, other)
            fresh = await box.execute("print(f)")
            assert fresh.generation == 2 and fresh.error_type == "NameError"
            crashed = await box.execute("import os; os._exit(1)", timeout_s=7)
            assert crashed.status == "lost", crashed
            assert not containers(client, box)

    with closing(docker.from_env()) as client:
        asyncio.run(exercise(client))


def test_missing_image(tmp_path):
    async def exercise():
        config = SandboxConfig(image="agent-math-missing:" + uuid4().hex, storage_root=tmp_path)
        async with SandboxManager("bad", config) as box:
            with pytest.raises(SandboxStartupError):
                await box.execute("print('should never execute')")

    asyncio.run(exercise())


def test_memory_limit_and_cleanup(tmp_path):
    async def exercise(client):
        config = SandboxConfig(storage_root=tmp_path, memory_limit_mb=1024)
        async with SandboxManager("memory", config) as box:
            await box.start()
            (container,) = containers(client, box)
            assert container.attrs["HostConfig"]["Memory"] == 1024**3
            result = await box.execute("payload = bytearray(1200 * 1024**2)", timeout_s=20)
            assert result.status == "memory_exceeded", result
            assert not containers(client, box)

    with closing(docker.from_env()) as client:
        asyncio.run(exercise(client))
