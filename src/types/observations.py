from typing import Literal

from pydantic import NonNegativeInt

from src.types.memory import Record, Refs


class Observation(Record):
    status: Literal["success", "error", "timeout", "rejected", "unknown"]
    content: str
    artifact_ids: Refs = ()
    duration_ms: NonNegativeInt = 0
    truncated: bool = False
