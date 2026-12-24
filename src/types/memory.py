from datetime import datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
)

Text = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
Refs = tuple[Text, ...]
TaskStatus = Literal["pending", "in_progress", "completed", "blocked", "abandoned"]
KnowledgeKind = Literal["assumption", "hypothesis", "definition", "observation", "conclusion"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Task(Record):
    objective: Text
    constraints: Refs = ()
    success_criteria: Refs = ()
    required_outputs: Refs = ()


class SubTask(Record):
    id: Text
    description: Text
    status: TaskStatus = "pending"
    dependencies: Refs = ()
    result_ids: Refs = ()


def _default_kind() -> KnowledgeKind:
    return "observation"


class KnowledgeDraft(Record):
    statement: Text
    kind: KnowledgeKind = Field(default_factory=_default_kind)
    evidence_ids: Refs = Field(default_factory=tuple)
    depends_on: Refs = Field(
        default_factory=tuple,
        description="Existing knowledge IDs only (K1, K2). Use [] for no dependencies.",
    )


class KnowledgeEntry(KnowledgeDraft):
    id: Text
    status: Literal["unverified", "supported", "refuted", "disputed"] = "unverified"
    created_at_step: NonNegativeInt
    subtask_id: Text | None = None


class Verification(Record):
    knowledge_id: Text
    method: Literal["numerical", "symbolic", "logical", "source", "formal"]
    outcome: Literal["passed", "failed", "inconclusive"]
    evidence_ids: Refs
    details: Text


class FailureDraft(Record):
    approach: Text
    reason: Text
    category: Literal[
        "mathematical", "implementation", "resource_limit", "invalid_assumption", "inconclusive"
    ]
    related_step_ids: tuple[PositiveInt, ...] = Field(default_factory=tuple)
    retry_conditions: Refs = Field(default_factory=tuple)


class FailedApproach(FailureDraft):
    id: Text


class WorkspaceItem(Record):
    name: Text
    kind: Literal["variable", "function", "module", "file", "plot", "dataset"]
    description: Text
    created_at_step: NonNegativeInt
    session_generation: PositiveInt
    available: bool = True


class Document(Record):
    source_id: Text
    url: Text
    format: Literal["html", "pdf"]
    retrieved_at: datetime
    pages: tuple[str, ...]


class PassageLocation(Record):
    source_id: Text
    passage: PositiveInt
    page: PositiveInt | None = None


class Citation(Record):
    id: Text
    title: Text
    url: Text
    retrieved_at: datetime
    provider: Text | None = None
    location: PassageLocation | None = None


class Source(Citation):
    excerpts: Refs = ()
    related_knowledge_ids: Refs = ()

    def citation(self) -> Citation:
        return Citation(
            id=self.id,
            title=self.title,
            url=self.url,
            provider=self.provider,
            location=self.location,
            retrieved_at=self.retrieved_at,
        )


class MemoryUpdate(Record):
    new_knowledge: tuple[KnowledgeDraft, ...] = Field(default_factory=tuple)
    new_hypotheses: Refs = Field(default_factory=tuple)
    completed_subtasks: Refs = Field(
        default_factory=tuple,
        description="Bare IDs of existing subtasks (T1, T2). Use [] for no completions.",
    )
    new_subtasks: Refs = Field(default_factory=tuple)
    failed_approaches: tuple[FailureDraft, ...] = Field(default_factory=tuple)
