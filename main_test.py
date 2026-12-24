"""Run the full-feature Lamport clock example, or ask a question of your own."""

import argparse
import asyncio
import csv
import os
import sys
from fractions import Fraction
from io import StringIO
from itertools import combinations
from pathlib import Path

from openai import AsyncOpenAI

from src.context import ContextPolicy, token_counter
from src.loop import AgentLoop, Budget, LoopPolicy, OpenAIModel, RunRequest
from src.memory import MemoryStore, WorkingMemory
from src.sandbox import InputFile
from src.types.actions import ExecuteCode, FinalAnswer
from src.types.state import RunResult
from src.verif import Verifier, parse_labeled
from src.web import DDGSSearch, DocumentReader

# Three processes exchange three messages. Rows are in program order for each process.
EVENTS = """process,event,kind,message
P,p1,local,
P,p2,send,m1
P,p3,local,
P,p4,receive,m3
Q,q1,local,
Q,q2,receive,m1
Q,q3,send,m2
Q,q4,local,
R,r1,local,
R,r2,receive,m2
R,r3,send,m3
R,r4,local,
"""
LIMITS = Budget(max_model_calls=20, max_output_tokens=32_000)
EXAMPLE = RunRequest(
    objective=(
        "Using Lamport's paper 'Time, Clocks, and the Ordering of Events in a Distributed "
        "System', state the Clock Condition and test it on the execution recorded in "
        "inputs/events.csv. Explain why the condition holds there and why its converse fails."
    ),
    constraints=(),
    required_outputs=(
        "clocks",
        "ordered_pairs",
        "violations",
        "condition_holds",
        "concurrent_fraction",
    ),
    input_files=("events.csv",),
    limits=LIMITS,
)


def expected_values(text: str = EVENTS) -> dict[str, str]:
    """Calculate the example's results on the host, independently of the agent."""
    rows = list(csv.DictReader(StringIO(text)))
    sends = {row["message"]: row["event"] for row in rows if row["kind"] == "send"}
    parents: dict[str, set[str]] = {}
    last: dict[str, str] = {}
    for row in rows:
        event, process = row["event"], row["process"]
        parents[event] = {last[process]} if process in last else set()
        if row["kind"] == "receive":
            parents[event].add(sends[row["message"]])
        last[process] = event

    def past(event: str) -> set[str]:
        return parents[event].union(*(past(p) for p in parents[event]))

    # Adding 1 after the latest predecessor gives the same values as Lamport's rules.
    def clock(event: str) -> int:
        return 1 + max((clock(p) for p in parents[event]), default=0)

    ordered = [(a, b) for b in parents for a in past(b)]
    violations = [(a, b) for a, b in ordered if clock(a) >= clock(b)]
    pairs = len(list(combinations(parents, 2)))
    return {
        "clocks": str([clock(e) for e in parents]),
        "ordered_pairs": str(len(ordered)),
        "violations": str(violations),
        "condition_holds": str(not violations),
        "concurrent_fraction": str(Fraction(pairs - len(ordered), pairs)),
    }


def value_gaps(answer: FinalAnswer) -> list[str]:
    """Compare claimed values by meaning, and separate format problems from wrong results."""
    verifier = Verifier()
    claims: dict[str, list[str]] = {}
    for claim in answer.claims:
        label = claim.statement.partition(":")[0].strip()
        claims.setdefault(label, []).append(claim.statement)
    missing, unreadable, wrong = [], [], []
    for label, value in expected_values().items():
        # An empty list of violations may also be reported as a count.
        accepted = [value, "0"] if value == "[]" else [value]
        parsed = [parse_labeled(statement) for statement in claims.get(label, [])]
        values = [item[1] for item in parsed if item]
        expected = [item[1] for v in accepted if (item := parse_labeled(f"{label}: {v}"))]
        if not parsed:
            missing.append(label)
        elif not values:
            unreadable.append(label)
        elif not all(any(verifier.same_values(e, v) for e in expected) for v in values):
            wrong.append(label)
    gaps = []
    if missing:
        gaps.append(f"Add a claim written as 'label: value' for {', '.join(missing)}.")
    if unreadable:
        gaps.append(
            f"Only the format needs correcting for {', '.join(unreadable)}. After the label, "
            "write just a number, a fraction, True, False or a list such as [1, 2]. "
            "List clocks in file order."
        )
    if wrong:
        gaps.append(
            f"These values differ from the host's calculation: {', '.join(wrong)}. "
            "Recheck the simulation."
        )
    return gaps


def check_example(memory: WorkingMemory, answer: FinalAnswer) -> str | None:
    """Return every correction needed, without revealing the expected values."""
    if answer.unresolved:
        return None
    gaps = []
    refs = {ref for claim in answer.claims for ref in claim.evidence_ids}
    if not any(s.id in refs and s.location for s in memory.sources.values()):
        gaps.append("Read the paper with read_pdf and cite a returned passage S ID.")
    if not any(
        step.observation_id in refs and isinstance(step.action.action, ExecuteCode)
        for step in memory.trajectory
    ):
        gaps.append("Run the calculation in the sandbox and cite its observation ID.")
    gaps.extend(value_gaps(answer))
    return " ".join(gaps) or None


def coverage(store: MemoryStore, result: RunResult) -> dict[str, bool]:
    """List which features the example exercised successfully."""
    memory = store.load(result.run_id)
    done = [
        step
        for step in memory.trajectory
        if store.observation(result.run_id, step.observation_id).status == "success"
    ]
    tools = {step.action.action.type for step in done}
    cells = [step for step in done if isinstance(step.action.action, ExecuteCode)]
    generations = [step.session_generation for step in cells]
    checks = {(check.scope, check.outcome) for check in memory.verifications}
    return {
        "Web search": "web_search" in tools,
        "PDF reading": "read_pdf" in tools,
        "Local document search": "search_document" in tools,
        "Memory recall": "recall_memory" in tools,
        "Input file read in sandbox": any(
            "events.csv" in step.action.action.code
            for step in cells
            if isinstance(step.action.action, ExecuteCode)
        ),
        "Several cells in one session": len(generations) > len(set(generations)),
        "Exported plot": bool(result.artifact_ids),
        "Subtasks completed with results": any(
            task.status == "completed" and task.result_ids for task in memory.plan
        ),
        "Explicit claim check": "verify_claim" in tools,
        "Verified quotation": ("quotation", "passed") in checks,
        "Verified printed value": ("printed_value", "passed") in checks,
        "Verified identity": ("identity", "passed") in checks,
        "Answer accepted by host check": result.stop_reason == "objective_met",
    }


async def main(
    question: str | None = None,
    *,
    stream: bool = True,
    search: DDGSSearch | None = None,
    strict_verification: bool = False,
    resume: str | None = None,
) -> None:
    Path("data").mkdir(exist_ok=True)
    async with AsyncOpenAI() as client:
        with MemoryStore("data/runs.sqlite3") as store:
            example = question is None
            if resume:
                try:
                    example = store.load(resume).task.objective == EXAMPLE.objective
                except KeyError:
                    sys.exit(f"Unknown run {resume}")
            if example:
                search = search or DDGSSearch()
            model = OpenAIModel(client, os.environ["OPENAI_MODEL"])
            loop = AgentLoop(
                model,
                store,
                stream=stream,
                search=search,
                documents=DocumentReader() if search else None,
                inputs=[InputFile(filename="events.csv", data=EVENTS.encode())]
                if example
                else [],
                checker=check_example if example else None,
                budget=LIMITS,
                policy=LoopPolicy(
                    max_tokens_per_call=8192,
                    require_verified_claims=strict_verification,
                    revise_claims=True,
                ),
                # Reserve room for the output schema, which counts as model input.
                context_policy=ContextPolicy(max_input_tokens=32_000, reserve_tokens=3000),
                count_tokens=token_counter(model.model),
            )
            if resume:
                result = await loop.resume(resume)
            elif question is None:
                result = await loop.run(EXAMPLE)
            else:
                result = await loop.run(RunRequest(objective=question, limits=LIMITS))
            print(result.model_dump_json(indent=2))
            if example and stream:
                print("\nFeatures exercised", file=sys.stderr)
                for name, used in coverage(store, result).items():
                    print(f"  [{'x' if used else ' '}] {name}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-stream", action="store_true", help="Print only the final JSON")
    parser.add_argument(
        "--strict-verification",
        action="store_true",
        help="Require every submitted claim to pass an automated check",
    )
    parser.add_argument(
        "question", nargs="?", help="Research question (defaults to the Lamport clock example)"
    )
    parser.add_argument("--resume", metavar="RUN_ID", help="Continue a run after a crash")
    parser.add_argument(
        "--web-search",
        action="store_true",
        help="Enable DDGS and document retrieval for a custom question",
    )
    parser.add_argument(
        "--search-backend", help="DDGS backend or comma-separated list (default auto)"
    )
    args = parser.parse_args()
    if args.resume and args.question is not None:
        parser.error("--resume continues a saved question. Omit the new question")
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
    asyncio.run(
        main(
            args.question,
            stream=not args.no_stream,
            search=search,
            strict_verification=args.strict_verification,
            resume=args.resume,
        )
    )
