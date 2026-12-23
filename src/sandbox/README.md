# Scientific sandbox

## Build and test

Run these commands from the repository root with a local Linux Docker daemon and Python 3.11 or newer.

```sh
uv sync --locked
docker build --force-rm -t agent-math-sandbox:local src/sandbox/runtime
uv run pytest -q
AGENT_MATH_DOCKER_TESTS=1 uv run pytest -q
```

Only the build needs network access. The Docker suite uses disposable containers, including two simultaneous sessions and a controlled memory-limit test. The host adapters never execute a cell locally. A missing image fails startup.

## Run a calculation

```python
import asyncio
from uuid import uuid4

from src.memory import MemoryStore
from src.sandbox import SandboxManager
from src.types.memory import Task


async def main() -> None:
    with MemoryStore() as store:
        run = store.create(uuid4().hex, Task(objective="Evaluate an exact rational"))
        async with SandboxManager(run.state.run_id, memory=run) as sandbox:
            first = await sandbox.execute("from sage.all import QQ\nx = QQ(1) / 3")
            assert first.status == "ok", first.stderr
            second = await sandbox.execute("print(x + x)", timeout_s=10)
            assert second.stdout.strip() == "2/3", second.stderr
            print(second.stdout)
            print(sandbox.files.root)


asyncio.run(main())
```

- Create one manager for each run. Construction and entering the async context are lazy. Use `await sandbox.start()` to prewarm. The controller serializes all operations. Pass a shorter per-cell deadline through `timeout_s`.
- With an attached memory manager, `execute_step(decision, input_tokens=..., output_tokens=...)` handles `begin` and `record` for an `ExecuteCode` decision. Do not record that decision twice. Without attached memory the caller can use `result.observation()`, `result.workspace_updates` and `result.session_lost`.
- `await sandbox.inspect()` returns the most recent cell's bounded inventory. Detection of changes to objects mutated in place is best effort. A Python error may leave prior assignments intact.
- `await sandbox.reset()` replaces the session. Timeout, memory exhaustion or interpreter loss retires it immediately. The next execution starts a clean generation. Only staged inputs are copied back. No previous computations are replayed. Cancellation propagates after cleanup.
- Use `async with` or call `await sandbox.close()`. A cleanup error blocks reuse. On application restart, the controller can call `await asyncio.to_thread(reconcile, active_run_ids)` with the **complete set of active run IDs for this daemon**. This removes owned containers for inactive runs. Import `reconcile` from `src.sandbox`.

## Files and provenance

Stage data with `await sandbox.upload(InputFile(filename="points.csv", data=csv_bytes))`. Inside the container the working directory is `/workspace`. Use `inputs/`, `data/`, `scripts/` and `tmp/` for working files. Write exports directly into `plots/` or `outputs/`.

New or changed regular files in the export directories are collected after each cell. Nested paths, links, unsupported formats and files over quota are excluded. Use simple filenames with an alphanumeric first character. Accepted suffixes are PNG, PDF, NPY, CSV, TXT, JSON, MD and PY. File checks cover names, UTF-8 or binary signatures and sizes. Treat contents as untrusted. Never run exports or unpickle them on the host.

Each accepted artifact has an opaque host key. Use `sandbox.files.root / artifact.storage_key` to locate it after teardown. The default directory is `data/runs/<sha256-of-run-id>/`. It includes original inputs, artifact metadata, and `sandbox.jsonl` containing the environment, code, result and generation history. This directory can contain sensitive research data. It persists until removed by the host. Use a file-backed `MemoryStore` for durable controller checkpoints.

## Runtime contract

The Docker image pins SageMath 10.7 by digest and adds a hash-checked Z3 wheel. The host pins `llm-sandbox` 0.3.46. Its interactive session uses an image-bundled IPython runner and bounded transfers in place of the default runtime installation and archive copies. Retest these adapter hooks when changing the library version.

The runtime uses an unprivileged UID, a read-only root, temporary in-memory storage, disabled external networking, no host mounts, dropped capabilities and Docker resource limits. The daemon must enforce these settings. The workspace and temporary filesystem share the container memory budget. The host defaults in `SandboxConfig` include 2 CPUs, 4 GiB RAM, 128 processes, 60 seconds per cell and 600 seconds per run. Text has both a character and byte limit. Large text is saved when it fits the export quotas.

This design targets a local, single-user Linux deployment. Docker shares the host kernel. Generated code can alter its own workspace and interpreter, so execution output alone does not establish mathematical correctness.
