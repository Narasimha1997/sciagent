import asyncio
import json
import math
import re
import sys
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Literal

from src.memory import MemoryManager, WorkingMemory
from src.types.actions import Claim, ExecuteCode
from src.types.memory import CheckResult
from src.types.observations import Observation
from src.verif import prose

Outcome = Literal["passed", "failed", "inconclusive"]
Assessment = tuple[Claim, CheckResult]
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d{1,3})?")
FRACTION = re.compile(r"[-+]?\d+/\d*[1-9]\d*")
BOOLEANS = {"true": True, "false": False}
Value = Fraction | bool
LABEL = re.compile(r"([a-zA-Z][a-zA-Z0-9_ .,()=|/-]{0,63}):\s*(.+)")
ARITHMETIC = re.compile(r"(?:[0-9eE +.*/()^~≈=\-]|sqrt|exp|log|sin|cos)+")
MAX_CLAIMS = 32
MAX_EQUATIONS = 64
UNSUPPORTED = "Provide a verbatim sentence, a labeled value, or a checkable equation."


@dataclass(frozen=True)
class Item:
    """A printed value and half a unit in its last decimal place, if it has decimals."""

    value: Value
    rounding: Fraction | None = None


def _item(raw: str) -> Item | None:
    raw = raw.strip()
    if len(raw) > 64:
        return None
    if raw.casefold() in BOOLEANS:
        return Item(BOOLEANS[raw.casefold()])
    if FRACTION.fullmatch(raw):
        return Item(Fraction(raw))
    if not NUMBER.fullmatch(raw):
        return None
    number = Decimal(raw)
    exponent = number.as_tuple().exponent
    rounded = "." in raw and isinstance(exponent, int) and exponent < 0
    return Item(Fraction(number), Fraction(10) ** exponent / 2 if rounded else None)


def _values(raw: str) -> tuple[Item, ...] | None:
    raw = raw.strip()
    parts = [raw]
    if (raw[:1], raw[-1:]) in {("[", "]"), ("(", ")")}:
        inner = raw[1:-1].strip().removesuffix(",")
        parts = inner.split(",") if inner else []
    if len(parts) > 128:
        return None
    items = [_item(part) for part in parts]
    if any(item is None for item in items):
        return None
    return tuple(item for item in items if item is not None)


def parse_labeled(text: str) -> tuple[str, tuple[Item, ...]] | None:
    """Read a statement such as 'total: 4' or 'weights: [0.2, 0.8]'."""
    match = LABEL.fullmatch(text.strip())
    if match and (values := _values(match[2])) is not None:
        return match[1].strip(), values
    return None


def _sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+", " ".join(text.split()))


def _quotes(statement: str, excerpt: str) -> bool:
    """Match one or more complete, consecutive sentences."""
    text = statement.strip()
    if len(text) > 2 and (text[0], text[-1]) in {('"', '"'), ("\u201c", "\u201d")}:
        text = text[1:-1]
    quoted, source = _sentences(text), _sentences(excerpt)
    size = len(quoted)
    return any(source[i : i + size] == quoted for i in range(len(source) - size + 1))


def _show(value: Fraction) -> str:
    return f"{Decimal(value.numerator) / Decimal(value.denominator):.6g}"


async def _math(
    statements: list[str], absolute: float, relative: float, timeout: float
) -> list[tuple[Outcome, str]]:
    try:
        async with asyncio.timeout(timeout):
            worker = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                str(Path(__file__).with_name("_math.py")),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env={},
            )
            try:
                output, _ = await worker.communicate(
                    json.dumps([statements, absolute, relative]).encode()
                )
            finally:
                if worker.returncode is None:
                    with suppress(ProcessLookupError):
                        worker.kill()
                    await worker.communicate()
            if worker.returncode == 0:
                results: list[tuple[Outcome, str]] = json.loads(output)
                if len(results) == len(statements):
                    return results
    except (OSError, ValueError):
        pass
    return [("inconclusive", "Arithmetic worker unavailable or resource limit reached.")] * len(
        statements
    )


class Verifier:
    def __init__(self, *, absolute: float = 1e-9, relative: float = 1e-9, timeout: float = 6):
        if (
            any(not math.isfinite(v) or v < 0 for v in (absolute, relative, timeout))
            or not timeout
        ):
            raise ValueError("Expected finite nonnegative tolerances and a positive timeout.")
        self.absolute = absolute
        self.relative = relative
        self.timeout = timeout

    def _close(self, a: Value, b: Value) -> bool:
        if isinstance(a, bool) or isinstance(b, bool):
            return a is b
        atol, rtol = Fraction(str(self.absolute)), Fraction(str(self.relative))
        return abs(a - b) <= max(atol, rtol * max(abs(a), abs(b)))

    def _rounds(self, short: Item, full: Item) -> bool:
        """Check whether a decimal is the other value rounded to fewer places."""
        if (
            short.rounding is None
            or isinstance(short.value, bool)
            or isinstance(full.value, bool)
            or (full.rounding is not None and full.rounding >= short.rounding)
        ):
            return False
        return abs(short.value - full.value) <= short.rounding

    def same_values(self, a: Sequence[Item], b: Sequence[Item]) -> bool:
        """Compare within the tolerances, allowing either side to be rounded."""
        return len(a) == len(b) and all(
            self._close(x.value, y.value) or self._rounds(x, y) or self._rounds(y, x)
            for x, y in zip(a, b, strict=True)
        )

    def conflict(self, state: WorkingMemory, claims: tuple[Claim, ...]) -> str | None:
        known = {
            (pair[0], frozenset(k.assumptions)): pair[1]
            for k in state.knowledge.values()
            if k.status == "supported" and (pair := parse_labeled(k.statement))
        }
        for claim in claims:
            pair = parse_labeled(claim.statement)
            if not pair:
                continue
            label, values = pair
            previous = known.setdefault((label, frozenset(claim.assumptions)), values)
            if not self.same_values(previous, values):
                return (
                    f"Conflicting values for {label}. Recheck the calculation or distinguish "
                    "the inputs and assumptions."
                )
        return None

    def _compare(
        self, label: str, expected: tuple[Item, ...], outputs: dict[str, Observation]
    ) -> CheckResult | None:
        pattern = re.compile(re.escape(label) + r"(?:\s*[:=]\s*|\s+)(.*)")
        refs = []
        mismatch = []
        residual = Fraction(0)
        rounded = False
        for ref, obs in outputs.items():
            if obs.status != "success" or obs.truncated:
                continue
            for line in obs.content.splitlines():
                match = pattern.fullmatch(line.strip())
                if not match or (values := _values(match[1])) is None:
                    continue
                refs.append(ref)
                if len(values) != len(expected):
                    mismatch.append(ref)
                    continue
                for a, b in zip(expected, values, strict=True):
                    if not isinstance(a.value, bool) and not isinstance(b.value, bool):
                        residual = max(residual, abs(a.value - b.value))
                    if self._close(a.value, b.value):
                        continue
                    if self._rounds(a, b):
                        rounded = True
                    else:
                        mismatch.append(ref)
        if not refs:
            return None
        note = (
            " Accepted values rounded to the decimals stated in the claim." if rounded else ""
        )
        conflict = f" Disagreement in {', '.join(dict.fromkeys(mismatch))}." if mismatch else ""
        return CheckResult(
            method="numerical",
            scope="printed_value",
            outcome="failed" if mismatch else "passed",
            evidence_ids=tuple(dict.fromkeys(refs)),
            details=f"Compared {label} with printed values. Max residual {_show(residual)}, "
            f"atol={self.absolute}, rtol={self.relative}.{note}{conflict}",
        )

    def suggest(self, memory: MemoryManager, checks: list[Assessment]) -> list[str]:
        """Show how to rewrite unconfirmed claims so that they can be checked."""
        state = memory.state
        hints = []
        used = {claim.statement for claim, check in checks if check.outcome == "passed"}
        for i, (claim, check) in enumerate(checks, 1):
            if check.outcome == "passed":
                continue
            wanted = {n for n in prose.numbers(claim.statement) if prose.distinctive(n)}
            lines = []
            outputs = {
                r: memory.observation(r) for r in claim.evidence_ids if r not in state.sources
            }
            for ref, output in outputs.items():
                for line in output.content.splitlines():
                    parsed = parse_labeled(re.sub(r"\s*=\s*", ": ", line.strip(), count=1))
                    if not parsed or len(line) > 200:
                        continue
                    label = parsed[0]
                    value = line.strip()[len(label) :].lstrip(" :=")
                    text = f"{label}: {value}"
                    named = re.search(rf"(?<!\w){re.escape(label)}(?!\w)", claim.statement)
                    if text not in used and (
                        (len(label) >= 4 and named) or wanted & set(prose.numbers(value))
                    ):
                        # A label printed with several values can't be checked.
                        result = self._compare(*parsed, outputs)
                        if not result or result.outcome != "passed":
                            continue
                        used.add(text)
                        lines.append(f"'{text}' ({ref})")
            if lines:
                hints.append(f"Claim {i}: use {', '.join(lines[:3])}.")
            elif sources := [r for r in claim.evidence_ids if r in state.sources]:
                hints.append(
                    f"Claim {i}: copy one complete sentence word for word from "
                    f"{' or '.join(sources[:3])}, without quotation marks or added words."
                )
        return hints

    async def _partial(
        self, state: WorkingMemory, claims: dict[int, Claim], outputs: dict[str, Observation]
    ) -> dict[int, CheckResult]:
        """Check the quotes, calculations and numbers inside prose claims."""
        sums = {i: prose.equations(claim.statement) for i, claim in claims.items()}
        statements = list(
            dict.fromkeys(f"rounded:{a}={b}" for found in sums.values() for a, b in found)
        )[:MAX_EQUATIONS]
        verdicts: dict[str, str] = {}
        if statements:
            results = await _math(statements, self.absolute, self.relative, self.timeout)
            verdicts = {s: r[0] for s, r in zip(statements, results, strict=True)}
        texts = {
            ref: outputs[ref].content
            if ref in outputs
            else "\n".join(state.sources[ref].excerpts)
            for ref in dict.fromkeys(r for claim in claims.values() for r in claim.evidence_ids)
        }
        known = prose.index(texts)

        def close(a: float, b: float) -> bool:
            return math.isclose(a, b, rel_tol=self.relative, abs_tol=0)

        checked = {}
        for i, claim in claims.items():
            text = claim.statement[: prose.MAX_LENGTH]
            notes: list[str] = []
            missing: list[str] = []
            refs: list[str] = []
            settled: set[str] = set()
            sentence = " ".join(claim.statement.split())
            if len(sentence.split()) >= prose.MIN_QUOTE_WORDS and sentence[-1] in ".!?":
                # Words before it, such as a heading or 'It is false that', were left out.
                for r in claim.evidence_ids:
                    if r in state.sources and sentence in " ".join(texts[r].split()):
                        notes.append(f"Appears in {r} as part of a longer sentence.")
                        refs.append(r)
                        break
            for quote in prose.quotes(text):
                ref = next(
                    (
                        r
                        for r in claim.evidence_ids
                        if r in state.sources and quote in " ".join(texts[r].split())
                    ),
                    None,
                )
                if ref:
                    notes.append(f"The quote appears in {ref}.")
                    refs.append(ref)
                else:
                    missing.append("the quote")
            for left, right in sums[i]:
                verdict = verdicts.get(f"rounded:{left}={right}")
                if verdict == "passed":
                    notes.append(f"{left} = {right} is correct.")
                    settled.update(prose.numbers(f"{left} = {right}"))
                elif verdict == "failed":
                    missing.append(f"{left} = {right}")
            numbers = dict.fromkeys(prose.numbers(text))
            found: dict[str, list[str]] = {}
            evidence = {ref: known[ref] for ref in claim.evidence_ids}
            for raw in numbers:
                if not prose.distinctive(raw):
                    continue
                if ref := prose.locate(raw, prose.is_percent(text, raw), evidence, close):
                    found.setdefault(ref, []).append(raw)
                elif raw not in settled:
                    missing.append(raw)
            for ref, values in found.items():
                notes.append(f"Found in {ref}: {', '.join(values)}.")
                refs.append(ref)
            if missing:
                notes.append(f"Not confirmed: {', '.join(missing)}.")
            matched = bool(notes) and not missing
            short = [
                raw for raw in numbers if not prose.distinctive(raw) and raw not in settled
            ]
            if matched and short:
                notes.append(f"Too short to confirm: {', '.join(short)}.")
            checked[i] = CheckResult(
                method="numerical" if any(r in outputs for r in refs) else "source",
                scope="partial" if matched else "unsupported",
                outcome="inconclusive",
                evidence_ids=tuple(dict.fromkeys(refs)) or claim.evidence_ids,
                details=" ".join(dict.fromkeys(notes or [UNSUPPORTED]))[:1000],
            )
        return checked

    async def assess(
        self, memory: MemoryManager, claims: tuple[Claim, ...]
    ) -> list[Assessment]:
        if len(claims) > MAX_CLAIMS:
            raise ValueError(f"Submit at most {MAX_CLAIMS} claims per decision.")
        state = memory.state
        cells = {
            step.observation_id
            for step in state.trajectory
            if isinstance(step.action.action, ExecuteCode)
        }
        outputs: dict[str, Observation] = {}
        checked: dict[int, CheckResult] = {}
        equations: dict[int, str] = {}
        sentences: dict[int, Claim] = {}
        for i, claim in enumerate(claims):
            text = claim.statement.strip()
            refs = claim.evidence_ids
            if not refs or any(r not in cells and r not in state.sources for r in refs):
                raise ValueError("Provide original source or calculation IDs for each check.")
            for ref in refs:
                if ref in cells and ref not in outputs:
                    outputs[ref] = memory.observation(ref)
                if ref in outputs and outputs[ref].status != "success":
                    raise ValueError(f"Unsuccessful observation {ref}")
                if ref in state.sources and not state.sources[ref].excerpts:
                    raise ValueError(f"Missing excerpt for {ref}")
            if text.startswith("identity:") or (
                len(text) <= 500 and ("=" in text or "≈" in text) and ARITHMETIC.fullmatch(text)
            ):
                equations[i] = text
                continue
            if labeled := parse_labeled(text):
                result = self._compare(*labeled, {r: outputs[r] for r in refs if r in outputs})
                if result:
                    checked[i] = result
                    continue
            for ref in refs:
                source = state.sources.get(ref)
                if source and any(_quotes(text, excerpt) for excerpt in source.excerpts):
                    checked[i] = CheckResult(
                        method="source",
                        scope="quotation",
                        outcome="passed",
                        evidence_ids=(ref,),
                        details=f"Matched complete sentences in {ref}. Attribution only.",
                    )
                    break
            if i not in checked:
                sentences[i] = claim
        checked.update(await self._partial(state, sentences, outputs))
        if equations:
            results = await _math(
                list(equations.values()), self.absolute, self.relative, self.timeout
            )
            for i, (outcome, detail) in zip(equations, results, strict=True):
                claim = claims[i]
                if (
                    outcome == "failed"
                    and claim.assumptions
                    and equations[i].startswith("identity:")
                ):
                    outcome = "inconclusive"
                    detail = (
                        "Check the counterexample against the stated assumptions. " + detail
                    )
                checked[i] = CheckResult(
                    scope="identity"
                    if equations[i].startswith("identity:")
                    else "recomputation",
                    method="numerical"
                    if "~=" in equations[i] or "≈" in equations[i]
                    else "symbolic",
                    outcome=outcome,
                    evidence_ids=claim.evidence_ids,
                    details=detail,
                )
        return [(c, checked[i]) for i, c in enumerate(claims)]
