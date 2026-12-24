from collections.abc import Callable
from enum import StrEnum
from typing import Self

from pydantic import NonNegativeInt, PositiveInt, model_validator

from src.types.memory import Record

TokenCounter = Callable[[str], int]


def byte_count(text: str) -> int:
    return len(text.encode("utf-8"))


def model_counter(model: str) -> TokenCounter:
    import tiktoken

    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("o200k_base")
    return lambda text: len(encoding.encode_ordinary(text))


def estimate_tokens(text: str) -> int:
    """Estimate tokens conservatively at three UTF-8 bytes each."""
    return (byte_count(text) + 2) // 3


def token_counter(model: str) -> TokenCounter:
    """Use the model tokenizer, or an estimate when it is missing or cannot download."""
    try:
        return model_counter(model)
    except (ImportError, OSError):
        return estimate_tokens


class ContextBudgetError(ValueError):
    pass


class Pressure(StrEnum):
    NORMAL = "normal"
    SOFT = "soft"
    COMPRESSED = "compressed"
    COMPACT = "compact"
    HARD = "hard"


class ContextPolicy(Record):
    max_input_tokens: PositiveInt = 32_000
    reserve_tokens: NonNegativeInt = 0
    soft_threshold: float = 0.50
    compression_threshold: float = 0.70
    compaction_threshold: float = 0.80
    hard_threshold: float = 0.90
    retained_recent_steps: NonNegativeInt = 5
    max_observation_tokens: PositiveInt = 3000

    @model_validator(mode="after")
    def check_limits(self) -> Self:
        if not (
            0
            < self.soft_threshold
            < self.compression_threshold
            < self.compaction_threshold
            < self.hard_threshold
            <= 1
        ):
            raise ValueError("Context thresholds must increase in (0, 1]")
        if self.reserve_tokens >= self.max_input_tokens:
            raise ValueError("Reserve must leave room for model input")
        return self

    @property
    def capacity(self) -> int:
        return self.max_input_tokens - self.reserve_tokens

    @property
    def hard_limit(self) -> int:
        return int(self.capacity * self.hard_threshold)

    def pressure(self, used: int) -> Pressure:
        ratio = used / self.capacity
        if ratio >= self.hard_threshold:
            return Pressure.HARD
        if ratio >= self.compaction_threshold:
            return Pressure.COMPACT
        if ratio >= self.compression_threshold:
            return Pressure.COMPRESSED
        if ratio >= self.soft_threshold:
            return Pressure.SOFT
        return Pressure.NORMAL

    def observation_limit(self, used: int) -> int:
        base = min(self.max_observation_tokens, self.capacity // 3)
        if used >= self.compression_threshold * self.capacity:
            return min(base, max(384, base // 4))
        if used >= self.soft_threshold * self.capacity:
            return min(base, max(384, base // 2))
        return base
