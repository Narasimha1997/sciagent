from typing import Literal

from pydantic import Field, NonNegativeInt, PositiveInt

from src.types.memory import MemoryUpdate, Record, Refs, Text


class ExecuteCode(Record):
    type: Literal["execute_code"]
    code: Text
    rerun: bool = Field(
        default_factory=bool, description="True only for an intentional repeat."
    )


class WebSearch(Record):
    type: Literal["web_search"]
    query: Text


class WebFetch(Record):
    type: Literal["web_fetch"]
    source_id: Text
    query: Text | None = None
    offset: NonNegativeInt = Field(default_factory=int)


class ReadPDF(Record):
    type: Literal["read_pdf"]
    source_id: Text
    query: Text | None = None
    page: PositiveInt | None = None
    offset: NonNegativeInt = Field(default_factory=int)


class SearchDocument(Record):
    type: Literal["search_document"]
    source_id: Text
    query: Text
    offset: NonNegativeInt = Field(default_factory=int)


DocumentAction = WebFetch | ReadPDF | SearchDocument


class RecallMemory(Record):
    type: Literal["recall_memory"]
    ids: Refs = Field(default_factory=tuple)
    query: Text | None = None
    offset: NonNegativeInt = Field(default_factory=int)


class Claim(Record):
    statement: Text = Field(
        description="One fact that the answer to the question depends on, in a form that can be "
        "checked, with no words around it. Use "
        "'label: value' copied from a printed line, a complete sentence copied word for word "
        "from the cited passage, an equation such as 1 - 0.25 = 0.75, or 'identity: ...'. "
        "Put explanations and paraphrases in answer instead.",
    )
    assumptions: Refs = Field(default_factory=tuple)
    evidence_ids: Refs = Field(
        default_factory=tuple,
        description="Use S IDs for sources and passages. Reserve obs- IDs for successful code.",
    )


class VerifyClaim(Record):
    type: Literal["verify_claim"]
    claim: Claim


class FinalAnswer(Record):
    type: Literal["final_answer"]
    answer: Text
    claims: tuple[Claim, ...] = Field(default_factory=tuple)
    limitations: Refs = Field(
        default_factory=tuple,
        description="Scope caveats, idealizations and limits on generalizing the results.",
    )
    unresolved: Refs = Field(
        default_factory=tuple,
        description=(
            "Only requested results that remain missing or unsupported. Each item makes "
            "the run partial. Use [] when all requested results are supported."
        ),
    )


class AgentStep(Record):
    objective: Text | None = None
    memory_update: MemoryUpdate = Field(default_factory=MemoryUpdate)
    action: ExecuteCode | WebSearch | DocumentAction | RecallMemory | VerifyClaim | FinalAnswer
