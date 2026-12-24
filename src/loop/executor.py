import asyncio
from collections.abc import Callable
from time import monotonic

from src.context import ContextManager
from src.context.renderer import encode
from src.loop.budget import LoopPolicy
from src.loop.evaluator import Reviewer, normalize_citations, review
from src.memory import MemoryManager
from src.memory.working import UnknownMemoryReference
from src.sandbox import InputFile, SandboxConfig, SandboxManager
from src.types.actions import (
    AgentStep,
    DocumentAction,
    ExecuteCode,
    FinalAnswer,
    RecallMemory,
    WebSearch,
)
from src.types.memory import MemoryUpdate, Source
from src.types.observations import Observation
from src.web.documents import retrieve_document
from src.web.reader import DocumentError, DocumentReader
from src.web.search import Search, SearchHit, SearchRateLimited, collect_sources

__all__ = ["Executor", "SandboxFactory", "Search", "SearchHit", "sandbox_factory"]

SandboxFactory = Callable[[MemoryManager, SandboxConfig], SandboxManager]


def sandbox_factory(memory: MemoryManager, config: SandboxConfig) -> SandboxManager:
    return SandboxManager(memory.state.run_id, config, memory=memory)


class Executor:
    def __init__(
        self,
        memory: MemoryManager,
        policy: LoopPolicy,
        config: SandboxConfig,
        factory: SandboxFactory | None,
        inputs: tuple[InputFile, ...],
        search: Search | None,
        documents: DocumentReader | None,
        checker: Reviewer | None,
    ):
        self.memory = memory
        self.policy = policy
        self.config = config
        self.factory = factory
        self.inputs = inputs
        self.search = search
        self.documents = documents
        self.checker = checker
        self.sandbox: SandboxManager | None = None
        self.tools = ["recall_memory", "final_answer"]
        if self.factory:
            self.tools.append("execute_code")
        if self.search:
            self.tools.append("web_search")
        if self.documents:
            self.tools.extend(("web_fetch", "read_pdf", "search_document"))

    def _resolve_subtasks(self, step: AgentStep) -> AgentStep:
        update = step.memory_update
        if not update.completed_subtasks:
            return step
        plan = self.memory.state.plan
        descriptions: dict[str, list[str]] = {}
        for task in plan:
            descriptions.setdefault(task.description, []).append(task.id)

        def resolve(ref: str) -> str:
            if ref.startswith("T") and ref[1:].isdecimal():
                return ref
            matches = descriptions.get(ref, [])
            return matches[0] if len(matches) == 1 else ref

        refs = tuple(resolve(ref) for ref in update.completed_subtasks)
        update = update.model_copy(update={"completed_subtasks": refs})
        return step.model_copy(update={"memory_update": update})

    def prepare(self, step: AgentStep) -> tuple[AgentStep, str | None]:
        action = step.action
        if action.type not in self.tools:
            raise ValueError(f"Unavailable tool. Choose from {', '.join(self.tools)}.")
        if (
            isinstance(action, ExecuteCode)
            and len(action.code.encode()) > self.config.max_code_bytes
        ):
            raise ValueError("Code exceeds the sandbox size limit.")
        if isinstance(action, WebSearch) and len(action.query) > 2048:
            raise ValueError("Shorten the search query.")
        if isinstance(action, DocumentAction):
            if action.source_id not in self.memory.state.sources:
                raise ValueError("Use an existing source ID such as S1 from web_search.")
            if action.query and len(action.query) > 512:
                raise ValueError("Use at most 512 characters for document search.")
        step = self._resolve_subtasks(step)
        if isinstance(action, FinalAnswer):
            step = step.model_copy(update={"action": normalize_citations(self.memory, action)})
        try:
            self.memory.validate_step(step)
        except UnknownMemoryReference as exc:
            if not isinstance(action, FinalAnswer) or any(
                draft.kind == "assumption" for draft in step.memory_update.new_knowledge
            ):
                raise
            step = step.model_copy(update={"memory_update": MemoryUpdate()})
            self.memory.validate_step(step)
            return step, str(exc)[:320]
        return step, None

    async def execute(
        self,
        context: ContextManager,
        step: AgentStep,
        remaining: float,
        inputs: int,
        outputs: int,
    ) -> None:
        action = step.action
        if isinstance(action, ExecuteCode):
            if self.sandbox is None:
                assert self.factory is not None
                self.sandbox = self.factory(self.memory, self.config)
                if self.sandbox.memory is not self.memory:
                    raise ValueError("Sandbox must share the active memory")
                for item in self.inputs:
                    await self.sandbox.upload(item)
            await self.sandbox.execute_step(
                step,
                timeout_s=min(remaining, self.config.execution_timeout),
                input_tokens=inputs,
                output_tokens=outputs,
            )
        elif isinstance(action, RecallMemory):
            context.execute_recall(step, input_tokens=inputs, output_tokens=outputs)
        else:
            number = self.memory.begin(step)
            sources: list[Source] = []
            document = None
            if isinstance(action, FinalAnswer):
                gap = review(self.memory.state, action, self.checker)
                result = Observation(
                    status="rejected" if gap else "success", content=gap or "Answer reviewed."
                )
            elif isinstance(action, DocumentAction):
                assert self.documents is not None
                try:
                    async with asyncio.timeout(min(remaining, self.policy.document_timeout)):
                        result, sources, document = await retrieve_document(
                            action, self.memory, self.documents
                        )
                except TimeoutError:
                    result = Observation(
                        status="timeout", content="Document retrieval timed out."
                    )
                except DocumentError as exc:
                    result = Observation(status="error", content=str(exc))
            else:
                result, sources = await self._search(action, remaining)
            self.memory.record(
                number,
                result,
                input_tokens=inputs,
                output_tokens=outputs,
                sources=sources,
                document=document,
            )

    async def _search(
        self, action: WebSearch, remaining: float
    ) -> tuple[Observation, list[Source]]:
        assert self.search is not None
        start = monotonic()
        try:
            async with asyncio.timeout(min(remaining, self.policy.search_timeout)):
                hits = await self.search.search(action.query, self.policy.search_limit)
            snippets, sources = collect_sources(
                hits, self.memory.state.sources, self.policy.search_limit
            )
        except TimeoutError:
            return Observation(status="timeout", content="Search timed out."), []
        except SearchRateLimited:
            return Observation(
                status="error", content="Search rate limited. Avoid immediate retries."
            ), []
        except Exception:  # noqa: BLE001
            return Observation(status="error", content="Search provider unavailable."), []

        return Observation(
            status="success" if snippets else "error",
            content=encode(snippets) if snippets else "No results. Reformulate the query.",
            duration_ms=int((monotonic() - start) * 1000),
        ), sources

    async def close(self) -> None:
        if self.sandbox is not None:
            await self.sandbox.close()
