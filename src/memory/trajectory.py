from datetime import datetime

from pydantic import NonNegativeInt, PositiveInt

from src.types.actions import AgentStep
from src.types.memory import Record, Text


class TrajectoryStep(Record):
    step_id: PositiveInt
    session_generation: PositiveInt
    action: AgentStep
    observation_id: Text
    timestamp: datetime
    duration_ms: NonNegativeInt
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
