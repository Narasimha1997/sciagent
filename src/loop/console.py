from typing import Protocol, TextIO

from src.types.actions import (
    AgentStep,
    DocumentAction,
    ExecuteCode,
    ReadPDF,
    RecallMemory,
    VerifyClaim,
    WebSearch,
)
from src.types.events import EventType, LoopEvent
from src.types.observations import Observation
from src.types.state import RunResult


class RunView(Protocol):
    """Receive live progress. Calls are synchronous and must return quickly."""

    def objective(self, snapshot: str) -> None: ...

    def event(
        self, event: LoopEvent, step: AgentStep | None, obs: Observation | None
    ) -> None: ...

    def finish(self, result: RunResult) -> None: ...


def _clean(text: str) -> str:
    return "".join(c if c.isprintable() or c in "\n\t" else repr(c)[1:-1] for c in text)


def _block(text: str, limit: int = 4000) -> str:
    if len(text) > limit:
        text = text[: limit // 2] + "\n… [console preview shortened] …\n" + text[-limit // 2 :]
    return "    " + _clean(text.rstrip("\n")).replace("\n", "\n    ")


class ConsoleStream:
    def __init__(self, file: TextIO):
        self.file = file
        self._draft = ""
        self._closed = False

    def _write(self, text: str, *, end: str = "\n") -> None:
        if self._closed:
            return
        try:
            print(text, file=self.file, end=end, flush=True)
        except (OSError, ValueError):
            self._closed = True

    def objective(self, snapshot: str) -> None:
        text = _clean(snapshot[:512]).replace("\n", " ")
        if text and text != self._draft and text.startswith(self._draft):
            prefix = "" if self._draft else "  Objective  "
            self._write(prefix + text[len(self._draft) :], end="")
            self._draft = text

    def event(self, event: LoopEvent, step: AgentStep | None, obs: Observation | None) -> None:
        if self._draft:
            self._write("")
        previous, self._draft = self._draft, ""
        kind = event.kind
        if kind in (EventType.RUN_STARTED, EventType.RUN_RESUMED):
            title = "Resuming" if kind == EventType.RUN_RESUMED else "Starting"
            self._write(f"{title} run {_clean(event.run_id)}")
        elif kind == EventType.MODEL_CALLED:
            u = event.usage
            self._write(f"\n[Turn {u.iterations} · request {u.model_calls}] Thinking…")
        elif kind == EventType.DECISION_RECEIVED and step and step.objective:
            text = _clean(step.objective[:512]).replace("\n", " ")
            if text != previous:
                self._write(f"  Objective  {text}")
        elif kind == EventType.ACTION_STARTED and step:
            action = step.action
            if isinstance(action, ExecuteCode):
                self._write(f"  Sandbox · Python\n{_block(action.code)}")
            elif isinstance(action, WebSearch):
                self._write(f"  Web search\n{_block(action.query)}")
            elif isinstance(action, DocumentAction):
                label = action.type.replace("_", " ").capitalize().replace("pdf", "PDF")
                page = (
                    f" · page {action.page}"
                    if isinstance(action, ReadPDF) and action.page
                    else ""
                )
                self._write(
                    f"  {label} · {_clean(action.source_id)}{page} · offset {action.offset}"
                )
                if action.query:
                    self._write(_block(action.query))
            elif isinstance(action, VerifyClaim):
                self._write(f"  Verify claim\n{_block(action.claim.statement)}")
            elif isinstance(action, RecallMemory):
                refs = ", ".join(action.ids)
                query = f"query={action.query!r}" if action.query else ""
                self._write(
                    f"  Recall · offset {action.offset}\n{_block(f'{refs} {query}'.strip())}"
                )
            else:
                self._write("  Reviewing answer…")
        elif obs:
            label = f"  Result · {event.detail} · {obs.status} · {obs.duration_ms} ms"
            if obs.truncated:
                label += " · truncated"
            self._write(label)
            if obs.content:
                self._write(_block(obs.content))
            if obs.artifact_ids:
                self._write("  Artifacts\n" + _block(", ".join(obs.artifact_ids)))
        elif kind in (
            EventType.MODEL_FAILED,
            EventType.DECISION_REJECTED,
            EventType.MEMORY_UPDATE_SKIPPED,
            EventType.REFLECTION_TRIGGERED,
        ):
            label = kind.value.replace("_", " ").capitalize()
            self._write(f"  {label}\n{_block(event.detail)}")

    def finish(self, result: RunResult) -> None:
        usage = result.usage
        self._write(f"\n[{result.status.value}] {result.stop_reason.value}")
        if result.answer:
            self._write("  Answer\n" + _block(result.answer.answer))
            if result.answer.limitations:
                self._write("  Limitations\n" + _block("\n".join(result.answer.limitations)))
        elif result.draft:
            self._write("  Rejected draft\n" + _block(result.draft.answer))
            self._write("  Reason\n" + _block(result.draft_feedback or ""))
        if not result.answer and result.findings:
            self._write("  Findings\n" + _block("\n".join(result.findings)))
        if result.unresolved:
            self._write("  Unresolved\n" + _block("\n".join(result.unresolved)))
        if result.verifications:
            self._write("  Verification")
            for check in result.verifications:
                self._write(
                    _block(
                        f"[{check.knowledge_id}] {check.method} · {check.outcome} · "
                        f"{check.statement or check.knowledge_id}\n{check.details}"
                    )
                )
        if result.unverified_claims:
            self._write(
                f"  Claims without a passing automated check  {len(result.unverified_claims)}"
            )
        if result.evidence_ids:
            self._write("  Evidence\n" + _block(", ".join(result.evidence_ids)))
        if result.citations:
            self._write("  Sources")
            for source in result.citations:
                location = ""
                if source.location:
                    if source.location.page:
                        location += f", p. {source.location.page}"
                    location += f", passage {source.location.passage}"
                self._write(_block(f"[{source.id}] {source.title}{location}\n{source.url}"))
        if result.diagnostic:
            self._write(_block(result.diagnostic))
        estimate = " (includes estimates)" if usage.estimated_calls else ""
        model_calls = "model call" if usage.model_calls == 1 else "model calls"
        tool_calls = "tool call" if usage.tool_calls == 1 else "tool calls"
        self._write(
            f"  {usage.elapsed_seconds:.1f}s · {usage.model_calls} {model_calls} · "
            f"{usage.tool_calls} {tool_calls} · {usage.input_tokens} input tokens · "
            f"{usage.output_tokens} output tokens{estimate}"
        )
