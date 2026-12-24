import re
from collections.abc import Callable
from hashlib import sha256

from src.loop.budget import LoopPolicy
from src.memory import MemoryManager, WorkingMemory
from src.types.actions import (
    Claim,
    DocumentAction,
    ExecuteCode,
    FinalAnswer,
    RecallMemory,
    VerifyClaim,
    WebSearch,
)
from src.types.observations import Observation
from src.types.state import Progress

Reviewer = Callable[[WorkingMemory, FinalAnswer], str | None]


def normalize_citations(memory: MemoryManager, answer: FinalAnswer) -> FinalAnswer:
    state = memory.state
    actions = {step.observation_id: step.action.action for step in state.trajectory}

    def normalize(claim: Claim) -> Claim:
        refs = claim.evidence_ids
        sources = [state.sources[ref] for ref in refs if ref in state.sources]
        documents = {s.location.source_id for s in sources if s.location}
        originals = {s.id for s in sources}
        originals.update(ref for ref in refs if isinstance(actions.get(ref), ExecuteCode))
        if not originals:
            return claim

        redundant = set()
        for ref in refs:
            action = actions.get(ref)
            if isinstance(action, DocumentAction):
                source = state.sources[action.source_id]
                parent = source.location.source_id if source.location else source.id
                if parent not in documents:
                    continue
            elif isinstance(action, RecallMemory):
                if originals.isdisjoint(action.ids):
                    continue
            elif isinstance(action, WebSearch):
                if not any(s.location is None for s in sources):
                    continue
            else:
                continue
            if memory.observation(ref).status == "success":
                redundant.add(ref)
        if not redundant:
            return claim
        return claim.model_copy(
            update={"evidence_ids": tuple(r for r in refs if r not in redundant)}
        )

    return answer.model_copy(update={"claims": tuple(normalize(c) for c in answer.claims)})


def evidence_gap(memory: WorkingMemory, claim: Claim) -> str | None:
    if not claim.evidence_ids:
        return "Each conclusion needs original evidence. Move conjectures to unresolved."
    for ref in claim.evidence_ids:
        if ref in memory.sources and not memory.sources[ref].excerpts:
            return f"{ref} is missing an excerpt."
        if ref.startswith("obs-"):
            action = memory.trajectory[int(ref[4:]) - 1].action.action
            if isinstance(action, WebSearch):
                return f"Replace {ref} in evidence_ids with a source S ID from web_search."
            if isinstance(action, DocumentAction):
                return f"Replace {ref} in evidence_ids with the passage S ID from the reader."
    return None


def review(
    memory: WorkingMemory, answer: FinalAnswer, checker: Reviewer | None
) -> tuple[str, ...]:
    """Return every correction so one revision can address them together."""
    gaps = []
    if not answer.claims and not answer.unresolved:
        gaps.append("Provide claims with evidence IDs or explicitly list unresolved questions.")
    for number, claim in enumerate(answer.claims, 1):
        if gap := evidence_gap(memory, claim):
            gaps.append(f"Claim {number}: {gap}")
        for entry in memory.knowledge.values():
            if (
                entry.status in {"disputed", "refuted"}
                and entry.statement.strip() == claim.statement.strip()
            ):
                gaps.append(f"Resolve the conflict with {entry.id} or withdraw this claim.")
    if not answer.unresolved:
        for entry in memory.knowledge.values():
            if entry.status == "disputed":
                gaps.append(f"Resolve the disputed finding {entry.id} or report the gap.")
            if (
                entry.kind == "assumption"
                and entry.status != "refuted"
                and not any(entry.statement in c.assumptions for c in answer.claims)
            ):
                gaps.append(
                    f"State the assumption from {entry.id} explicitly in claim assumptions."
                )
        for output in memory.task.required_outputs:
            if output.casefold() not in answer.answer.casefold():
                gaps.append(f"Include the requested output under the label {output!r}.")
    if checker and (gap := checker(memory, answer)):
        gaps.append(gap)
    return tuple(dict.fromkeys(gaps))


def fingerprint(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def evaluate(
    previous: Progress, memory: WorkingMemory, result: Observation, policy: LoopPolicy
) -> tuple[Progress, str, bool]:
    action = memory.trajectory[-1].action.action
    key = action.model_dump_json()
    if isinstance(action, WebSearch):
        key = " ".join(action.query.casefold().split())
    signature = fingerprint(key)
    error = ""
    if result.status != "success":
        detail = result.content.strip()
        if isinstance(action, ExecuteCode):
            lines = re.sub(r"\x1b\[[0-9;]*m", "", detail).splitlines()
            detail = next(
                (
                    line
                    for line in reversed(lines)
                    if re.match(r"^[\w.]+(?:Error|Exception):", line)
                ),
                detail,
            )
        error = fingerprint(result.status + detail)
    signals = {
        f"{k.id}:{k.status}"
        for k in memory.knowledge.values()
        if k.status in {"supported", "refuted"}
    }
    signals.update(ref for k in memory.knowledge.values() for ref in k.evidence_ids)
    signals.update(t.id for t in memory.plan if t.status == "completed" and t.result_ids)
    signals.update(
        fingerprint(c.model_dump_json(exclude={"step_id"}))
        for c in memory.verifications
        if c.outcome == "passed"
    )
    signals.update(
        fingerprint(s.url if not s.location else s.url + s.location.model_dump_json())
        for s in memory.sources.values()
        if s.excerpts
    )
    calculations = previous.calculations
    output = previous.last_output
    repeated_output = False
    outputs = previous.outputs
    new_output = False
    if (
        isinstance(action, ExecuteCode)
        and result.status == "success"
        and result.content.strip()
    ):
        output = fingerprint(result.content.strip())
        repeated_output = output == previous.last_output and not result.truncated
        new_output = output not in outputs
        if new_output:
            outputs = (*outputs, output)
        calculations = (*calculations, memory.trajectory[-1].observation_id)
    progress = Progress(
        calculations=calculations,
        last_output=output,
        outputs=outputs,
        last_action=signature,
        repetitions=previous.repetitions + 1 if signature == previous.last_action else 1,
        last_error=error,
        failures=previous.failures + 1
        if error and error == previous.last_error
        else int(bool(error)),
        # A new calculation pauses the stagnation count. Only new evidence resets it.
        stagnant=0
        if signals.difference(previous.signals)
        else previous.stagnant + int(not new_output),
        signals=tuple(sorted(signals)),
    )
    if progress.failures >= policy.change_after_errors:
        return (
            progress,
            "Repeated failure. Try a different implementation. "
            + (result.content[:1000] if isinstance(action, FinalAnswer | VerifyClaim) else ""),
            progress.failures > policy.change_after_errors,
        )
    if progress.repetitions >= policy.repeat_after:
        return (
            progress,
            "Change strategy. The same action was repeated.",
            progress.repetitions > policy.repeat_after,
        )
    if progress.stagnant >= policy.reflect_after:
        return (
            progress,
            "Review failed approaches and assumptions. Replan and seek new evidence.",
            progress.stagnant >= 2 * policy.reflect_after,
        )
    if isinstance(action, FinalAnswer | VerifyClaim) and result.status == "rejected":
        return progress, result.content[:1000], False
    if repeated_output:
        return (
            progress,
            "Same output as the previous calculation. Reuse the evidence or test a different invariant.",
            False,
        )
    return progress, "", False
