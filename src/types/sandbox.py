from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal
from uuid import uuid4

from pydantic import Field, NonNegativeInt, PositiveInt

from src.types.memory import Record, Text, WorkspaceItem
from src.types.observations import Observation


class SandboxStatus(StrEnum):
    PENDING = "pending"
    STARTING = "starting"
    READY = "ready"
    EXECUTING = "executing"
    RESETTING = "resetting"
    FAILED = "failed"
    CLOSED = "closed"


class SandboxState(Record):
    session_id: str = Field(default_factory=lambda: uuid4().hex)
    run_id: Text
    status: SandboxStatus = SandboxStatus.PENDING
    generation: NonNegativeInt = 0
    execution_count: int = 0
    failure_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_used_at: datetime | None = None


class InputFile(Record):
    filename: Text
    data: bytes


class Artifact(Record):
    id: str
    run_id: str
    execution_id: str
    generation: PositiveInt
    filename: str
    mime_type: str
    size_bytes: NonNegativeInt
    storage_key: str
    created_at: datetime
    sha256: str


class VariableInfo(Record):
    name: Text
    type_name: Text
    kind: Literal["module", "function", "variable", "file", "dataset", "plot"]
    shape: tuple[NonNegativeInt, ...] | None = None
    length: NonNegativeInt | None = None
    preview: str | None = None
    version: str
    last_updated_step: NonNegativeInt = 0


class WorkspaceSnapshot(Record):
    generation: NonNegativeInt
    items: tuple[VariableInfo, ...] = ()
    truncated: bool = False

    @property
    def variables(self) -> dict[str, VariableInfo]:
        return {item.name: item for item in self.items if item.kind == "variable"}

    @property
    def functions(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.items if item.kind == "function")

    @property
    def imports(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.items if item.kind == "module")

    @property
    def files(self) -> tuple[VariableInfo, ...]:
        return tuple(item for item in self.items if item.kind in {"file", "plot", "dataset"})


class WorkspaceDelta(Record):
    created: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()


class ExecutionStatus(StrEnum):
    SUCCESS = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"
    MEMORY_EXCEEDED = "memory_exceeded"
    SESSION_LOST = "lost"
    REJECTED = "rejected"


class ExecutionResult(Record):
    execution_id: str
    session_id: str
    generation: NonNegativeInt
    status: ExecutionStatus
    stdout: str = ""
    stderr: str = ""
    error_type: str | None = None
    traceback: str | None = None
    elapsed_ms: NonNegativeInt
    truncated: bool = False
    artifacts: tuple[Artifact, ...] = ()
    warnings: tuple[str, ...] = ()
    workspace_delta: WorkspaceDelta = WorkspaceDelta()
    workspace_updates: tuple[WorkspaceItem, ...] = ()

    @property
    def duration_ms(self) -> int:
        return self.elapsed_ms

    @property
    def artifact_ids(self) -> tuple[str, ...]:
        return tuple(a.id for a in self.artifacts)

    @property
    def session_lost(self) -> bool:
        return self.status in {
            ExecutionStatus.TIMEOUT,
            ExecutionStatus.MEMORY_EXCEEDED,
            ExecutionStatus.SESSION_LOST,
        }

    def observation(self) -> Observation:
        status: Literal["success", "error", "timeout", "rejected"] = "error"
        if self.status == ExecutionStatus.SUCCESS:
            status = "success"
        elif self.status == ExecutionStatus.TIMEOUT:
            status = "timeout"
        elif self.status == ExecutionStatus.REJECTED:
            status = "rejected"
        return Observation(
            status=status,
            content="\n".join(filter(None, (self.stdout, self.stderr, *self.warnings))),
            artifact_ids=self.artifact_ids,
            duration_ms=self.elapsed_ms,
            truncated=self.truncated,
        )
