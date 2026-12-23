import asyncio
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from time import monotonic
from typing import Protocol

from src.context import ContextManager
from src.context.renderer import encode
from src.loop.budget import LoopPolicy
from src.loop.evaluator import Reviewer, review
from src.memory import MemoryManager
from src.sandbox import InputFile, SandboxConfig, SandboxManager
from src.types.actions import AgentStep, ExecuteCode, FinalAnswer, RecallMemory, WebSearch
from src.types.memory import Record, Source, Text
from src.types.observations import Observation


class SearchHit(Record):
    title: Text
    url: Text
    excerpt: Text
    provider: Text


class Search(Protocol):
    async def search(self, query: str, limit: int) -> Sequence[SearchHit]: ...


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
        checker: Reviewer | None,
    ):
        self.memory = memory
        self.policy = policy
        self.config = config
        self.factory = factory
        self.inputs = inputs
        self.search = search
        self.checker = checker
        self.sandbox: SandboxManager | None = None
        self.tools = ["recall_memory", "final_answer"]
        if self.factory:
            self.tools.append("execute_code")
        if self.search:
            self.tools.append("web_search")

    def validate(self, step: AgentStep) -> None:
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
        self.memory.validate_step(step)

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
            if isinstance(action, FinalAnswer):
                gap = review(self.memory.state, action, self.checker)
                result = Observation(
                    status="rejected" if gap else "success", content=gap or "Answer reviewed."
                )
            else:
                result, sources = await self._search(action, remaining)
            self.memory.record(
                number, result, input_tokens=inputs, output_tokens=outputs, sources=sources
            )

    async def _search(
        self, action: WebSearch, remaining: float
    ) -> tuple[Observation, list[Source]]:
        assert self.search is not None
        start = monotonic()
        sources: list[Source] = []
        try:
            async with asyncio.timeout(min(remaining, self.policy.search_timeout)):
                hits = await self.search.search(action.query, self.policy.search_limit)
            count = len(self.memory.state.sources)
            snippets = []
            for hit in hits[: self.policy.search_limit]:
                source = Source(
                    id=f"S{count + len(sources) + 1}",
                    title=hit.title,
                    url=hit.url,
                    excerpts=(hit.excerpt,),
                    retrieved_at=datetime.now(UTC),
                )
                sources.append(source)
                snippets.append(
                    {"id": source.id, "provider": hit.provider, "snippet": hit.excerpt}
                )
            content = encode(snippets) if sources else "No results. Reformulate the query."
            return Observation(
                status="success" if sources else "error",
                content=content,
                duration_ms=int((monotonic() - start) * 1000),
            ), sources
        except TimeoutError:
            return Observation(status="timeout", content="Search timed out."), []
        except Exception:  # noqa: BLE001
            return Observation(status="error", content="Search provider unavailable."), []

    async def close(self) -> None:
        if self.sandbox is not None:
            await self.sandbox.close()
