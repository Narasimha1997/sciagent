from typing import Protocol

from src.types.memory import Record
from src.types.sandbox import (
    Artifact,
    ExecutionResult,
    InputFile,
    VariableInfo,
    WorkspaceSnapshot,
)


class Sandbox(Protocol):
    async def start(self) -> int: ...
    async def execute(
        self, code: str, *, timeout_s: float | None = None
    ) -> ExecutionResult: ...
    async def inspect(self) -> WorkspaceSnapshot: ...
    async def upload(self, file: InputFile) -> None: ...
    async def download(self, path: str) -> Artifact: ...
    async def reset(self) -> int: ...
    async def close(self) -> None: ...


class Cell(Record):
    stdout: str
    stderr: str
    success: bool
    error_type: str | None = None
    truncated: bool = False
    items: tuple[VariableInfo, ...] = ()
    incomplete: bool = False


class SandboxBackend(Protocol):
    """One generation. close() must be callable independently of a blocked worker."""

    def start(self) -> dict[str, object]: ...
    def execute(self, code: str, timeout: float) -> Cell: ...
    def upload(self, path: str, data: bytes) -> None: ...
    def download(self, path: str, limit: int) -> bytes: ...
    def close(self) -> None: ...
