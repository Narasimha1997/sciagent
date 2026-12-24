import argparse
import asyncio
import os
import re
from pathlib import Path

from openai import AsyncOpenAI

from src.loop import AgentLoop, Budget, OpenAIModel, RunRequest
from src.memory import MemoryStore, WorkingMemory
from src.types.actions import ExecuteCode, FinalAnswer
from src.web import DDGSSearch, DocumentReader

PAPER = re.compile(
    r"https?://arxiv\.org/(?:html|pdf)/1706\.03762(?:v\d+)?(?:\.pdf)?/?(?:[?#].*)?"
)


def check_example(memory: WorkingMemory, answer: FinalAnswer) -> str | None:
    if answer.unresolved:
        return None
    refs = {ref for claim in answer.claims for ref in claim.evidence_ids}
    if not any(
        s.id in refs and s.location and PAPER.fullmatch(s.url) for s in memory.sources.values()
    ):
        return "Use read_pdf on the original arXiv source and cite the returned passage ID."
    if not any(
        step.observation_id in refs and isinstance(step.action.action, ExecuteCode)
        for step in memory.trajectory
    ):
        return "Run the calculation in the sandbox and cite its observation ID."
    return None


async def main(
    question: str | None = None, *, stream: bool = True, search: DDGSSearch | None = None
) -> None:
    Path("data").mkdir(exist_ok=True)
    async with AsyncOpenAI() as client:
        with MemoryStore("data/runs.sqlite3") as store:
            model = OpenAIModel(client, os.environ["OPENAI_MODEL"])
            limits = Budget(max_model_calls=15)
            if question is None:
                loop = AgentLoop(
                    model,
                    store,
                    stream=stream,
                    search=search or DDGSSearch(),
                    documents=DocumentReader(),
                    checker=check_example,
                )
                request = RunRequest(
                    objective=(
                        "Use web_search to find Attention Is All You Need (arXiv:1706.03762). "
                        "Explain why the authors scale dot products by 1/sqrt(d_k). "
                        "Then use Python in the sandbox to test the effect of scaling. "
                        "Take q = [1, 2, 1, 0], K = [[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0]] "
                        "and V = [[1, 0], [0, 1], [1, 1]]. For d_k = 4, compare the weights "
                        "w = softmax(q @ K.T / sqrt(d_k)) with w = softmax(q @ K.T). "
                        "Report both weight vectors and both outputs w @ V. "
                        "How much does scaling change the largest attention weight?"
                    ),
                    constraints=(
                        (
                            "Use read_pdf on the arXiv source with query 'variance gradients'. "
                            "Cite the passage ID and the sandbox observation ID."
                        ),
                        "Check that each weight vector sums to one before rounding to six decimals.",
                        (
                            "This is a deterministic worked example. Put limits on generalization "
                            "in limitations. No statistical study or gradient measurement is requested."
                        ),
                    ),
                    limits=limits,
                )
            else:
                loop = AgentLoop(
                    model,
                    store,
                    stream=stream,
                    search=search,
                    documents=DocumentReader() if search else None,
                )
                request = RunRequest(objective=question, limits=limits)
            result = await loop.run(request)
            print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-stream", action="store_true", help="Print only the final JSON")
    parser.add_argument(
        "question", nargs="?", help="Research question (defaults to the attention experiment)"
    )
    parser.add_argument(
        "--web-search",
        action="store_true",
        help="Enable DDGS and document retrieval for a custom question",
    )
    parser.add_argument(
        "--search-backend", help="DDGS backend or comma-separated list (default auto)"
    )
    args = parser.parse_args()
    search = None
    if args.search_backend is not None:
        if args.question is not None and not args.web_search:
            parser.error("--search-backend requires --web-search for custom questions")
        try:
            search = DDGSSearch(args.search_backend)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.web_search:
        search = DDGSSearch()
    asyncio.run(main(args.question, stream=not args.no_stream, search=search))
