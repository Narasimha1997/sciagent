from typing import Literal

from pydantic import Field

from src.types.memory import MemoryUpdate, Record, Refs, Text


class ExecuteCode(Record):
    type: Literal["execute_code"]
    code: Text


class WebSearch(Record):
    type: Literal["web_search"]
    query: Text


class Claim(Record):
    statement: Text
    assumptions: Refs = Field(default_factory=tuple)
    evidence_ids: Refs = Field(default_factory=tuple)


class FinalAnswer(Record):
    type: Literal["final_answer"]
    answer: Text
    claims: tuple[Claim, ...] = Field(default_factory=tuple)
    unresolved: Refs = Field(default_factory=tuple)


class AgentStep(Record):
    memory_update: MemoryUpdate = Field(default_factory=MemoryUpdate)
    action: ExecuteCode | WebSearch | FinalAnswer
    objective: Text | None = None
