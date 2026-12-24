import asyncio
import math
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from functools import partial
from typing import Any, Self, TypeVar
from uuid import uuid4

from src.memory import MemoryManager
from src.sandbox.artifacts import RunFiles, export_name
from src.sandbox.backends.base import SandboxBackend
from src.sandbox.backends.llm_sandbox import LLMSandboxBackend
from src.sandbox.config import SandboxConfig
from src.sandbox.errors import CleanupError, SandboxError, SandboxStartupError, TransferError
from src.sandbox.execution import bounded_text
from src.sandbox.workspace import WorkspaceInspector
from src.types.actions import AgentStep, ExecuteCode
from src.types.sandbox import (
    Artifact,
    ExecutionResult,
    ExecutionStatus,
    InputFile,
    SandboxState,
    SandboxStatus,
    WorkspaceSnapshot,
)

T = TypeVar("T")


class SandboxManager:
    def __init__(
        self,
        run_id: str,
        config: SandboxConfig | None = None,
        *,
        memory: MemoryManager | None = None,
        backend_factory: Callable[
            [SandboxConfig, str, str, int], SandboxBackend
        ] = LLMSandboxBackend,
    ):
        if memory and memory.state.run_id != run_id:
            raise ValueError("Sandbox and memory belong to different runs")
        self.config = config or SandboxConfig()
        self.memory = memory
        self.state = SandboxState(
            run_id=run_id, generation=memory.state.session_generation - 1 if memory else 0
        )
        self.files = RunFiles(self.config, run_id)
        self.environment: dict[str, object] = {}
        self._factory = backend_factory
        self._backend: SandboxBackend | None = None
        self._worker: ThreadPoolExecutor | None = None
        self._workspace = WorkspaceInspector(0)
        self._lock = asyncio.Lock()
        self._timer: asyncio.TimerHandle | None = None
        self._deadline = time.monotonic() + self.config.run_timeout
        self._cleanup_error: CleanupError | None = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    def _state(self, status: SandboxStatus, **changes: object) -> None:
        self.state = self.state.model_copy(update={"status": status, **changes})

    def _available(self) -> None:
        if self._cleanup_error:
            raise self._cleanup_error
        if self.state.status == SandboxStatus.CLOSED:
            raise SandboxError("Sandbox is closed")
        if time.monotonic() >= self._deadline:
            raise SandboxError("Run deadline reached")

    def _arm_timer(self) -> None:
        if self._timer:
            self._timer.cancel()
        loop = asyncio.get_running_loop()
        delay = min(self.config.idle_timeout, self._deadline - time.monotonic())
        timer: asyncio.TimerHandle = loop.call_later(
            delay, lambda: loop.create_task(self._expire(timer))
        )
        self._timer = timer

    async def _expire(self, timer: asyncio.TimerHandle) -> None:
        async with self._lock:
            if self._timer is timer and self._backend:
                await self._discard(SandboxStatus.CLOSED)

    async def _call(self, func: Callable[..., T], *args: Any) -> T:
        return await asyncio.get_running_loop().run_in_executor(
            self._worker, partial(func, *args)
        )

    async def _retire(self) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if self._backend is None:
            return
        backend = self._backend
        self._backend = None
        self._workspace = WorkspaceInspector(self.state.generation)
        try:
            async with asyncio.timeout(self.config.cleanup_timeout):
                await asyncio.to_thread(backend.close)
        except Exception as exc:
            self._state(SandboxStatus.FAILED)
            self._cleanup_error = CleanupError(
                f"Cleanup unconfirmed for session {self.state.session_id}, generation {self.state.generation}"
            )
            raise self._cleanup_error from exc
        finally:
            if self._worker:
                self._worker.shutdown(wait=False, cancel_futures=True)
                self._worker = None

    async def _discard(self, status: SandboxStatus) -> None:
        if self._backend:
            await self._retire()
            if self.memory and self.memory.state.pending is None:
                self.memory.reset_workspace()
            self.files.event("retire", generation=self.state.generation, reason=status.value)
        self._state(status)

    async def _start(self) -> int:
        self._available()
        if self._backend:
            self._arm_timer()
            return self.state.generation
        generation = self.state.generation + 1
        self._state(SandboxStatus.STARTING)
        try:
            self._backend = self._factory(
                self.config, self.state.run_id, self.state.session_id, generation
            )
            self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="math-sandbox")
            async with asyncio.timeout(
                min(self.config.startup_timeout, self._deadline - time.monotonic())
            ):
                self.environment = await self._call(self._backend.start)
                for name, data in self.files.inputs.items():
                    await self._call(self._backend.upload, f"/workspace/inputs/{name}", data)
            self.files.event(
                "start",
                generation=generation,
                session_id=self.state.session_id,
                environment=self.environment,
            )
        except BaseException as exc:
            self._state(SandboxStatus.FAILED)
            await self._retire()
            if isinstance(exc, Exception):
                raise SandboxStartupError(
                    f"Could not start {self.config.image}: {exc}"
                ) from exc
            raise
        self._workspace = WorkspaceInspector(generation)
        self._state(SandboxStatus.READY, generation=generation)
        self._arm_timer()
        return generation

    async def start(self) -> int:
        async with self._lock:
            return await self._start()

    async def reset(self) -> int:
        async with self._lock:
            self._available()
            await self._discard(SandboxStatus.RESETTING)
            return await self._start()

    async def close(self) -> None:
        async with self._lock:
            if self._cleanup_error:
                raise self._cleanup_error
            await self._discard(SandboxStatus.CLOSED)

    async def inspect(self) -> WorkspaceSnapshot:
        async with self._lock:
            return self._workspace.snapshot

    @asynccontextmanager
    async def _transfer(self) -> AsyncIterator[None]:
        timeout = min(self.config.execution_timeout, self._deadline - time.monotonic())
        try:
            async with asyncio.timeout(timeout):
                yield
        except TransferError:
            raise
        except BaseException:
            await self._discard(SandboxStatus.FAILED)
            raise
        self._arm_timer()

    async def upload(self, file: InputFile) -> None:
        async with self._lock:
            self._available()
            await asyncio.to_thread(self.files.stage, file)
            if self._backend:
                async with self._transfer():
                    await self._call(
                        self._backend.upload, f"/workspace/inputs/{file.filename}", file.data
                    )

    async def _export(self, path: str, execution_id: str, expected: int | None) -> Artifact:
        export_name(path)
        if self._backend is None:
            raise SandboxError("No active session")
        limit = self.files.limit()
        if expected is not None and expected > limit:
            raise TransferError("Artifact too large")
        data = await self._call(self._backend.download, path, limit)
        if expected is not None and len(data) != expected:
            raise TransferError("Artifact changed during collection")
        return await asyncio.to_thread(
            self.files.save, path, data, execution_id, self.state.generation
        )

    async def download(self, path: str) -> Artifact:
        async with self._lock:
            self._available()
            async with self._transfer():
                return await self._export(path, uuid4().hex, None)

    async def execute(self, code: str, *, timeout_s: float | None = None) -> ExecutionResult:
        decision = AgentStep(action=ExecuteCode(type="execute_code", code=code))
        return await self.execute_step(decision, timeout_s=timeout_s)

    async def execute_step(
        self,
        decision: AgentStep,
        *,
        timeout_s: float | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> ExecutionResult:
        if not isinstance(decision.action, ExecuteCode):
            raise TypeError("Expected an execute_code action")
        code = decision.action.code
        timeout = self.config.execution_timeout if timeout_s is None else timeout_s
        if not math.isfinite(timeout) or timeout <= 0 or min(input_tokens, output_tokens) < 0:
            raise ValueError("Invalid timeout or token count")
        async with self._lock:
            self._available()
            action_id = uuid4().hex
            if len(code.encode()) > self.config.max_code_bytes:
                return ExecutionResult(
                    execution_id=action_id,
                    session_id=self.state.session_id,
                    generation=self.state.generation,
                    status=ExecutionStatus.REJECTED,
                    stderr="Cell exceeds size limit",
                    elapsed_ms=0,
                )
            await self._start()
            step = (
                self.memory.begin(decision) if self.memory else self.state.execution_count + 1
            )
            self._state(SandboxStatus.EXECUTING, execution_count=self.state.execution_count + 1)
            self.files.event(
                "dispatch",
                execution_id=action_id,
                step=step,
                generation=self.state.generation,
                code=code,
            )
            start = time.monotonic()
            limit = min(timeout, self.config.execution_timeout, self._deadline - start)
            cancelled = False
            try:
                async with asyncio.timeout(limit):
                    fields = await self._execute_cell(code, limit, step, action_id)
            except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001
                cancelled = isinstance(exc, asyncio.CancelledError)
                status = ExecutionStatus.SESSION_LOST
                if isinstance(exc, TimeoutError):
                    status = ExecutionStatus.TIMEOUT
                elif isinstance(exc, MemoryError):
                    status = ExecutionStatus.MEMORY_EXCEEDED
                fields = {
                    "status": status,
                    "error_type": type(exc).__name__,
                    "stderr": f"{type(exc).__name__}: session lost. Rebuild required objects.",
                }
                self._state(SandboxStatus.FAILED)
                await self._retire()

            result = ExecutionResult(
                execution_id=action_id,
                session_id=self.state.session_id,
                generation=self.state.generation,
                elapsed_ms=int((time.monotonic() - start) * 1000),
                **fields,
            )
            self._state(
                SandboxStatus.READY if self._backend else SandboxStatus.FAILED,
                failure_count=self.state.failure_count
                + int(result.status != ExecutionStatus.SUCCESS),
                last_used_at=datetime.now(UTC),
            )
            if self._backend:
                self._arm_timer()
            if self.memory:
                self.memory.record(
                    step,
                    result.observation(),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    workspace=result.workspace_updates,
                    session_lost=result.session_lost,
                )
            self.files.event("result", result=result.model_dump(mode="json"))
            if cancelled:
                raise asyncio.CancelledError
            return result

    async def _execute_cell(
        self, code: str, timeout: float, step: int, action_id: str
    ) -> dict[str, Any]:
        assert self._backend is not None
        cell = await self._call(self._backend.execute, code, timeout)
        stdout, stderr, clipped = bounded_text(cell.stdout, cell.stderr, self.config)
        delta, updates = self._workspace.update(cell.items, step, cell.incomplete)
        artifacts = []
        warnings = []
        if not cell.success:
            warnings.append("Earlier statements may have changed the workspace.")
        if cell.incomplete:
            output = "truncated" if cell.truncated or clipped else "complete"
            warnings.append(
                "Workspace listing is partial because it reached its item limit. "
                f"Captured output is {output}."
            )
        for item in cell.items:
            if item.name.startswith(("/workspace/outputs/", "/workspace/plots/")) and (
                item.name in delta.created or item.name in delta.modified
            ):
                try:
                    artifacts.append(await self._export(item.name, action_id, item.length))
                except TransferError as exc:
                    if len(warnings) < 5:
                        warnings.append(f"Skipped {item.name[:256]}: {exc}")
                    elif len(warnings) == 5:
                        warnings.append("Additional files skipped.")
        return {
            "status": ExecutionStatus.SUCCESS if cell.success else ExecutionStatus.ERROR,
            "stdout": stdout,
            "stderr": stderr,
            "error_type": cell.error_type,
            "traceback": stderr if not cell.success else None,
            "truncated": cell.truncated or clipped,
            "workspace_delta": delta,
            "workspace_updates": updates,
            "artifacts": tuple(artifacts),
            "warnings": tuple(warnings),
        }
