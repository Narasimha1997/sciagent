from datetime import datetime
from enum import StrEnum

from src.types.memory import Record
from src.types.state import Usage


class EventType(StrEnum):
    RUN_STARTED = "run_started"
    RUN_RESUMED = "run_resumed"
    ITERATION_STARTED = "iteration_started"
    CONTEXT_BUILT = "context_built"
    MODEL_CALLED = "model_called"
    MODEL_FAILED = "model_failed"
    DECISION_RECEIVED = "decision_received"
    DECISION_REJECTED = "decision_rejected"
    MEMORY_UPDATE_SKIPPED = "memory_update_skipped"
    ACTION_STARTED = "action_started"
    ACTION_COMPLETED = "action_completed"
    ACTION_FAILED = "action_failed"
    REFLECTION_TRIGGERED = "reflection_triggered"
    CHECKPOINT_SAVED = "checkpoint_saved"
    RUN_COMPLETED = "run_completed"


class LoopEvent(Record):
    run_id: str
    sequence: int
    timestamp: datetime
    kind: EventType
    step: int
    usage: Usage
    detail: str = ""
