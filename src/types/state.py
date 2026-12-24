from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat, PositiveInt

from src.types.actions import FinalAnswer
from src.types.memory import Citation, Record, Refs, Task, Text, Verification


class RunStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    COMPLETED_UNVERIFIED = "completed_unverified"
    PARTIAL = "partial"
    CANCELLED = "cancelled"
    FAILED = "failed"


class StopReason(StrEnum):
    OBJECTIVE_MET = "objective_met"
    MAX_ITERATIONS = "max_iterations"
    MODEL_LIMIT = "model_limit"
    TOOL_LIMIT = "tool_limit"
    TOKEN_LIMIT = "token_limit"
    TIME_LIMIT = "time_limit"
    COST_LIMIT = "cost_limit"
    CONTEXT_LIMIT = "context_limit"
    STAGNATION = "stagnation"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    REFUSAL = "refusal"
    USER_CANCELLED = "user_cancelled"
    FATAL_ERROR = "fatal_error"


class Budget(Record):
    model_config = ConfigDict(allow_inf_nan=False)
    max_iterations: PositiveInt = 30
    max_model_calls: PositiveInt = 20
    max_tool_calls: NonNegativeInt = 16
    max_output_tokens: PositiveInt = 16_000
    max_execution_seconds: PositiveFloat = 600
    max_cost_usd: PositiveFloat | None = None

    def constrained_by(self, limits: "Budget | None") -> "Budget":
        if limits is None:
            return self
        values = self.model_dump()
        for key, value in limits.model_dump(exclude_unset=True, exclude_none=True).items():
            values[key] = min(values[key], value) if values[key] is not None else value
        return Budget.model_validate(values)


class RunRequest(Task):
    input_files: Refs = ()
    limits: Budget | None = None


class Usage(Record):
    iterations: int = 0
    model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_calls: int = 0
    elapsed_seconds: float = 0
    cost_usd: float | None = None


class RunResult(Record):
    run_id: Text
    status: RunStatus
    stop_reason: StopReason
    answer: FinalAnswer | None
    findings: Refs
    evidence_ids: Refs
    unresolved: Refs
    artifact_ids: Refs
    usage: Usage
    citations: tuple[Citation, ...] = ()
    verifications: tuple[Verification, ...] = ()
    unverified_claims: Refs = ()
    draft: FinalAnswer | None = None
    draft_feedback: str | None = None
    diagnostic: str | None = None


class Progress(Record):
    last_action: str = ""
    repetitions: int = 0
    last_error: str = ""
    failures: int = 0
    stagnant: int = 0
    signals: Refs = ()
    calculations: Refs = ()
    last_output: str = ""
    outputs: Refs = ()


class AgentState(BaseModel):
    run_id: Text
    budget: Budget
    input_files: Refs = ()
    usage: Usage = Usage()
    progress: Progress = Progress()
    sequence: int = 0
    last_step: int = 0
    feedback: str = ""
    retries: int = 0
    transient_retries: int = 0
    last_rejection: str = ""
    rejection_count: int = 0
    status: RunStatus = RunStatus.RUNNING
    stop_reason: StopReason | None = None
    result: RunResult | None = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
