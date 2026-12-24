import asyncio
import json
import logging
import shutil
from collections.abc import AsyncIterator, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.context import ContextPolicy
from src.context.budget import TokenCounter, estimate_tokens
from src.loop import AgentLoop, Budget, LoopPolicy, Model, RunRequest
from src.loop.executor import SandboxFactory, sandbox_factory
from src.memory import MemoryStore
from src.sandbox import InputFile, SandboxConfig
from src.sandbox.artifacts import RunFiles, validate_file
from src.sandbox.config import MIB
from src.server.store import ACTIVE, Row, ServerStore
from src.types.actions import AgentStep
from src.types.events import EventType, LoopEvent
from src.types.observations import Observation
from src.types.state import RunResult
from src.web import DDGSSearch, DocumentReader, Search

log = logging.getLogger(__name__)
HEARTBEAT = 15
HISTORY = 3
HISTORY_CHARS = 1500
LIMITS = {
    "SCIAGENT_MAX_MODEL_CALLS": ("limits", "max_model_calls"),
    "SCIAGENT_MAX_TOOL_CALLS": ("limits", "max_tool_calls"),
    "SCIAGENT_MAX_ITERATIONS": ("limits", "max_iterations"),
    "SCIAGENT_MAX_OUTPUT_TOKENS": ("limits", "max_output_tokens"),
    "SCIAGENT_MAX_SECONDS": ("limits", "max_execution_seconds"),
    "SCIAGENT_MAX_TOKENS_PER_CALL": ("policy", "max_tokens_per_call"),
    "SCIAGENT_MAX_INPUT_TOKENS": ("context", "max_input_tokens"),
}
NOTICES = {
    EventType.MODEL_FAILED,
    EventType.DECISION_REJECTED,
    EventType.MEMORY_UPDATE_SKIPPED,
    EventType.REFLECTION_TRIGGERED,
}


class Conflict(Exception):
    """The request does not fit the current state. The message is shown to the user."""


@dataclass
class Settings:
    data: Path = Path("data")
    model: Model | None = None
    model_name: str = ""
    count_tokens: TokenCounter = estimate_tokens
    search: Search | None = field(default_factory=DDGSSearch)
    factory: SandboxFactory | None = sandbox_factory
    limits: Budget = field(
        default_factory=lambda: Budget(max_model_calls=20, max_output_tokens=32_000)
    )
    policy: LoopPolicy = field(
        default_factory=lambda: LoopPolicy(max_tokens_per_call=8192, revise_claims=True)
    )
    # Reserve room for the output schema, which counts as model input.
    context: ContextPolicy = field(
        default_factory=lambda: ContextPolicy(max_input_tokens=32_000, reserve_tokens=3000)
    )
    max_parallel_runs: int = 2

    @property
    def sandbox(self) -> SandboxConfig:
        return SandboxConfig(
            storage_root=self.data / "runs", run_timeout=self.limits.max_execution_seconds
        )

    def configure(self, env: Mapping[str, str]) -> None:
        """Apply the SCIAGENT_* limits. Empty values keep the defaults."""
        for name, (part, key) in LIMITS.items():
            if value := env.get(name, "").strip():
                current = getattr(self, part)
                values = {**current.model_dump(), key: value}
                try:
                    updated = type(current).model_validate(values, strict=False)
                except ValidationError as exc:
                    raise ValueError(f"{name}={value}: {exc.errors()[0]['msg']}") from None
                setattr(self, part, updated)


class _Live:
    """Wake every open stream of one active run."""

    def __init__(self) -> None:
        self.task: asyncio.Task[None] | None = None
        self.draft = ""
        self.stopping = False
        self.waiters: set[asyncio.Event] = set()

    def notify(self) -> None:
        for waiter in self.waiters:
            waiter.set()


class _Recorder:
    """Turn loop events into the messages shown by the web interface."""

    def __init__(self, manager: "RunManager", key: str, live: _Live):
        self.manager = manager
        self.key = key
        self.live = live

    def publish(self, kind: str, data: Row) -> None:
        self.live.draft = ""
        self.manager.store.add_event(self.key, kind, data)
        self.live.notify()

    def objective(self, snapshot: str) -> None:
        self.live.draft = snapshot[:512]
        self.live.notify()

    def event(self, event: LoopEvent, step: AgentStep | None, obs: Observation | None) -> None:
        usage = event.usage.model_dump(mode="json")
        if event.kind in (EventType.RUN_STARTED, EventType.RUN_RESUMED):
            self.manager.store.attach_run(self.key, event.run_id)
            self.publish("start", {"resumed": event.kind == EventType.RUN_RESUMED})
        elif event.kind == EventType.MODEL_CALLED:
            self.publish("thinking", {"usage": usage})
        elif event.kind == EventType.ACTION_STARTED and step:
            self.publish(
                "action",
                {"objective": step.objective, "action": step.action.model_dump(mode="json")},
            )
        elif obs:
            data = obs.model_dump(mode="json", exclude={"artifact_ids"})
            data["artifacts"] = self.manager.artifacts(event.run_id, obs.artifact_ids)
            self.publish("result", {"id": event.detail, "usage": usage, **data})
        elif event.kind in NOTICES:
            self.publish("notice", {"kind": event.kind.value, "text": event.detail})

    def finish(self, result: RunResult) -> None:
        pass


class RunManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        settings.data.mkdir(parents=True, exist_ok=True)
        self.memory = MemoryStore(settings.data / "runs.sqlite3")
        self.store = ServerStore(settings.data / "server.sqlite3")
        self.active: dict[str, _Live] = {}
        self.closing = False
        self._slots = asyncio.Semaphore(settings.max_parallel_runs)
        for key in self.store.interrupt_active():
            self.store.add_event(key, "interrupted", {})

    # Files

    def _uploads(self, session: str) -> Path:
        return self.settings.data / "uploads" / session

    async def upload(self, session: str, name: str, data: bytes) -> None:
        validate_file(name, data)
        config = self.settings.sandbox
        others = [f for f in self.store.files(session) if f["name"] != name]
        if len(others) >= config.max_artifacts:
            raise Conflict(f"A session holds up to {config.max_artifacts} files.")
        total = sum(f["size"] for f in others) + len(data)
        if total > config.max_total_artifact_size_mb * MIB:
            raise Conflict(
                f"A session holds up to {config.max_total_artifact_size_mb} MB of files."
            )
        digest = sha256(data).hexdigest()
        folder = self._uploads(session)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        await asyncio.to_thread((folder / digest).write_bytes, data)
        self.store.add_file(session, name, len(data), digest)
        self._prune(session)

    def delete_file(self, session: str, name: str) -> bool:
        deleted = self.store.delete_file(session, name)
        self._prune(session)
        return deleted

    def file_path(self, session: str, name: str) -> Path:
        for item in self.store.files(session):
            if item["name"] == name:
                return self._uploads(session) / str(item["sha256"])
        raise KeyError(name)

    def _prune(self, session: str) -> None:
        """Delete contents that no listed file or unfinished run needs."""
        needed = {f["sha256"] for f in self.store.files(session)}
        for run in self.store.runs(session):
            if run["status"] in (*ACTIVE, "interrupted"):
                needed.update(f["sha256"] for f in run["files"])
        for path in self._uploads(session).glob("*"):
            if path.name not in needed:
                path.unlink(missing_ok=True)

    def artifacts(self, run_id: str, ids: tuple[str, ...]) -> list[Row]:
        if not ids:
            return []
        saved = RunFiles(self.settings.sandbox, run_id).artifacts
        return [
            saved[key].model_dump(mode="json", include={"id", "filename", "mime_type"})
            for key in ids
            if key in saved
        ]

    def artifact(self, key: str, artifact: str) -> tuple[Path, str, str]:
        run_id = self.store.run(key)["run_id"]
        if not run_id:
            raise KeyError(artifact)
        files = RunFiles(self.settings.sandbox, run_id)
        item = files.artifacts[artifact]
        return files.root / item.storage_key, item.filename, item.mime_type

    # Runs

    def _history(self, session: str) -> tuple[str, ...]:
        entries = []
        for run in self.store.runs(session):
            answer = ((run["result"] or {}).get("answer") or {}).get("answer")
            if answer:
                entries.append(
                    f"Question: {run['question'][:HISTORY_CHARS]}\n"
                    f"Answer: {answer[:HISTORY_CHARS]}"
                )
        return tuple(entries[-HISTORY:])

    def start(self, session: str, question: str, options: Row) -> Row:
        self.store.session(session)
        if self.settings.model is None:
            raise Conflict("Set OPENAI_API_KEY and OPENAI_MODEL, then restart the server.")
        if self.closing:
            raise Conflict("The server is shutting down.")
        if any(run["status"] in ACTIVE for run in self.store.runs(session)):
            raise Conflict("Wait for the current run to finish, or stop it first.")
        # Validate before recording anything.
        files = self.store.files(session)
        request = RunRequest(
            objective=question,
            background=self._history(session) if options["history"] else (),
            input_files=tuple(f["name"] for f in files),
        )
        run = self.store.create_run(session, question, options, files)
        self._launch(run, request)
        return run

    def resume(self, key: str) -> None:
        run = self.store.run(key)
        if run["status"] != "interrupted":
            raise Conflict("Only an interrupted run can be resumed.")
        if self.settings.model is None:
            raise Conflict("Set OPENAI_API_KEY and OPENAI_MODEL, then restart the server.")
        if any(r["status"] in ACTIVE for r in self.store.runs(run["session_id"])):
            raise Conflict("Wait for the current run to finish, or stop it first.")
        if not run["run_id"]:
            raise Conflict("This run never started. Ask the question again.")
        self.store.set_status(key, "queued")
        self._launch(run, None)

    def _launch(self, run: Row, request: RunRequest | None) -> None:
        live = _Live()
        self.active[run["id"]] = live
        live.task = asyncio.create_task(self._execute(run, request, live))

    def _inputs(self, run: Row) -> list[InputFile]:
        folder = self._uploads(run["session_id"])
        return [
            InputFile(filename=f["name"], data=(folder / f["sha256"]).read_bytes())
            for f in run["files"]
        ]

    async def _execute(self, run: Row, request: RunRequest | None, live: _Live) -> None:
        key = run["id"]
        view = _Recorder(self, key, live)
        status, payload = "failed", None
        message = ""
        try:
            async with self._slots:
                self.store.set_status(key, "running")
                live.notify()
                result = await self._run_loop(run, request, view)
            status, payload = result.status.value, result.model_dump_json()
        except asyncio.CancelledError:
            status = "cancelled"
        except Exception:
            log.exception("Run %s failed", key)
            message = "The server could not finish this run. See its log for details."
        finally:
            try:
                self.store.set_status(key, status, payload)
                view.publish(
                    "finished",
                    {
                        "status": status,
                        "message": message,
                        "result": json.loads(payload) if payload else None,
                    },
                )
            finally:
                self.active.pop(key, None)
                live.notify()
                with suppress(OSError):
                    self._prune(run["session_id"])

    async def _run_loop(
        self, run: Row, request: RunRequest | None, view: _Recorder
    ) -> RunResult:
        settings = self.settings
        assert settings.model is not None
        options: dict[str, Any] = run["options"]
        search = settings.search if options["web_search"] else None
        loop = AgentLoop(
            settings.model,
            self.memory,
            budget=settings.limits,
            policy=settings.policy.model_copy(
                update={"require_verified_claims": options["strict"]}
            ),
            context_policy=settings.context,
            count_tokens=settings.count_tokens,
            sandbox_config=settings.sandbox,
            factory=settings.factory,
            search=search,
            documents=DocumentReader() if search else None,
            inputs=await asyncio.to_thread(self._inputs, run),
            view=view,
        )
        if request is None:
            return await loop.resume(run["run_id"])
        return await loop.run(request)

    async def stop(self, key: str) -> None:
        live = self.active.get(key)
        if live and live.task and not live.stopping:
            # A second cancellation could interrupt sandbox cleanup.
            live.stopping = True
            live.task.cancel()

    async def _settle(self, keys: list[str]) -> None:
        tasks = [live.task for k in keys if (live := self.active.get(k)) and live.task]
        for key in keys:
            await self.stop(key)
        await asyncio.gather(*tasks, return_exceptions=True)

    async def delete_session(self, session: str) -> None:
        self.store.session(session)
        await self._settle([run["id"] for run in self.store.runs(session)])
        runs = self.store.runs(session)
        self.store.delete_session(session)
        for run in runs:
            if run["run_id"]:
                self.memory.delete(run["run_id"])
                root = RunFiles(self.settings.sandbox, run["run_id"]).root
                await asyncio.to_thread(shutil.rmtree, root, True)
        await asyncio.to_thread(shutil.rmtree, self._uploads(session), True)

    async def stream(self, key: str, after: int) -> AsyncIterator[str]:
        """Replay stored events after a sequence number, then follow the run live."""
        waiter = asyncio.Event()
        live = self.active.get(key)
        if live:
            live.waiters.add(waiter)
        draft = ""
        try:
            while True:
                waiter.clear()
                finished = key not in self.active
                for sequence, kind, data in self.store.events(key, after):
                    after = sequence
                    yield f"id: {sequence}\nevent: {kind}\ndata: {data}\n\n"
                if finished or self.closing or live is None:
                    if finished:
                        yield "event: end\ndata: {}\n\n"
                    return
                if live.draft != draft:
                    draft = live.draft
                    if draft:
                        yield f"event: draft\ndata: {json.dumps({'text': draft})}\n\n"
                try:
                    async with asyncio.timeout(HEARTBEAT):
                        await waiter.wait()
                except TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            if live:
                live.waiters.discard(waiter)

    def release_streams(self) -> None:
        """End open streams so the server can shut down promptly."""
        self.closing = True
        for live in self.active.values():
            live.notify()

    async def close(self) -> None:
        self.release_streams()
        await self._settle(list(self.active))
        self.store.close()
        self.memory.close()
