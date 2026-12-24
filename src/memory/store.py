import sqlite3
from pathlib import Path
from types import TracebackType
from typing import Self

from src.memory.trajectory import TrajectoryStep
from src.memory.working import MemoryManager, WorkingMemory
from src.types.events import LoopEvent
from src.types.memory import Document, Task
from src.types.observations import Observation
from src.types.state import AgentState


class StaleMemoryError(RuntimeError):
    pass


class MemoryStore:
    def __init__(self, path: str | Path = ":memory:"):
        self._db = sqlite3.connect(path)
        self._db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS memory_runs (
                run_id TEXT PRIMARY KEY,
                revision INTEGER NOT NULL,
                snapshot TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS loop_events (
                run_id TEXT NOT NULL REFERENCES memory_runs(run_id),
                sequence INTEGER NOT NULL,
                revision INTEGER NOT NULL,
                event TEXT NOT NULL,
                checkpoint TEXT NOT NULL,
                PRIMARY KEY (run_id, sequence)
            );
            CREATE TABLE IF NOT EXISTS memory_steps (
                run_id TEXT NOT NULL REFERENCES memory_runs(run_id),
                step_id INTEGER NOT NULL,
                revision INTEGER NOT NULL,
                observation_id TEXT NOT NULL,
                step TEXT NOT NULL,
                observation TEXT NOT NULL,
                PRIMARY KEY (run_id, step_id),
                UNIQUE (run_id, observation_id)
            );
            CREATE TABLE IF NOT EXISTS memory_documents (
                run_id TEXT NOT NULL REFERENCES memory_runs(run_id),
                source_id TEXT NOT NULL,
                format TEXT NOT NULL,
                document TEXT NOT NULL,
                PRIMARY KEY (run_id, source_id, format)
            );
            CREATE TABLE IF NOT EXISTS model_failures (
                run_id TEXT NOT NULL REFERENCES memory_runs(run_id),
                sequence INTEGER NOT NULL,
                raw TEXT NOT NULL,
                PRIMARY KEY (run_id, sequence)
            );
        """)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    def create(self, run_id: str, task: Task) -> MemoryManager:
        state = WorkingMemory(run_id=run_id, task=task)
        with self._db:
            self._db.execute(
                "INSERT INTO memory_runs VALUES (?, 0, ?)",
                (run_id, state.model_dump_json(exclude={"trajectory"})),
            )
        return MemoryManager(self, state)

    def _commit(
        self,
        state: WorkingMemory,
        observation: Observation | None,
        document: Document | None = None,
    ) -> None:
        with self._db:
            result = self._db.execute(
                """UPDATE memory_runs SET revision = ?, snapshot = ?
                   WHERE run_id = ? AND revision = ?""",
                (
                    state.revision,
                    state.model_dump_json(exclude={"trajectory"}),
                    state.run_id,
                    state.revision - 1,
                ),
            )
            if result.rowcount != 1:
                raise StaleMemoryError(
                    f"Run {state.run_id} has changed. Reload before writing."
                )
            if document is not None:
                self._db.execute(
                    "INSERT INTO memory_documents VALUES (?, ?, ?, ?)",
                    (
                        state.run_id,
                        document.source_id,
                        document.format,
                        document.model_dump_json(),
                    ),
                )
            if observation is not None:
                step = state.trajectory[-1]
                self._db.execute(
                    "INSERT INTO memory_steps VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        state.run_id,
                        step.step_id,
                        state.revision,
                        step.observation_id,
                        step.model_dump_json(),
                        observation.model_dump_json(),
                    ),
                )

    def document(self, run_id: str, source_id: str, kind: str | None = None) -> Document | None:
        row = self._db.execute(
            """SELECT document FROM memory_documents WHERE run_id = ? AND source_id = ?
               AND (? IS NULL OR format = ?) ORDER BY format DESC LIMIT 1""",
            (run_id, source_id, kind, kind),
        ).fetchone()
        return Document.model_validate_json(row[0]) if row else None

    def delete(self, run_id: str) -> None:
        with self._db:
            for table in (
                "model_failures",
                "memory_documents",
                "memory_steps",
                "loop_events",
                "memory_runs",
            ):
                self._db.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))

    def load(self, run_id: str) -> WorkingMemory:
        row = self._db.execute(
            "SELECT snapshot FROM memory_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise KeyError(run_id)
        state = WorkingMemory.model_validate_json(row[0])
        rows = self._db.execute(
            """SELECT step FROM memory_steps
               WHERE run_id = ? AND revision <= ? ORDER BY step_id""",
            (run_id, state.revision),
        )
        steps = tuple(TrajectoryStep.model_validate_json(step) for (step,) in rows)
        return state.model_copy(update={"trajectory": steps})

    def resume(self, run_id: str) -> MemoryManager:
        state = self.load(run_id)
        manager = MemoryManager(self, state)
        if state.pending is not None:
            manager.record(
                len(state.trajectory) + 1,
                Observation(status="unknown", content="Interrupted before result commit"),
                session_lost=True,
            )
        else:
            manager.reset_workspace()
        return manager

    def observation(self, run_id: str, observation_id: str) -> Observation:
        row = self._db.execute(
            "SELECT observation FROM memory_steps WHERE run_id = ? AND observation_id = ?",
            (run_id, observation_id),
        ).fetchone()
        if row is None:
            raise KeyError(observation_id)
        return Observation.model_validate_json(row[0])

    def save_event(self, event: LoopEvent, state: AgentState, revision: int) -> None:
        if event.run_id != state.run_id or event.sequence != state.sequence:
            raise ValueError("Event and checkpoint do not match")
        with self._db:
            result = self._db.execute(
                """INSERT INTO loop_events
                   SELECT run_id, ?, revision, ?, ? FROM memory_runs
                   WHERE run_id = ? AND revision = ? AND ? =
                   (SELECT COALESCE(MAX(sequence), 0) + 1 FROM loop_events WHERE run_id = ?)""",
                (
                    event.sequence,
                    event.model_dump_json(),
                    state.model_dump_json(),
                    event.run_id,
                    revision,
                    event.sequence,
                    event.run_id,
                ),
            )
            if result.rowcount != 1:
                raise StaleMemoryError("Run changed during event commit")

    def save_failure(self, run_id: str, sequence: int, raw: str) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO model_failures VALUES (?, ?, ?)", (run_id, sequence, raw)
            )

    def failures(self, run_id: str) -> dict[int, str]:
        """Return rejected model replies keyed by their model_failed event sequence."""
        return dict(
            self._db.execute(
                "SELECT sequence, raw FROM model_failures WHERE run_id = ? ORDER BY sequence",
                (run_id,),
            ).fetchall()
        )

    def events(self, run_id: str) -> tuple[LoopEvent, ...]:
        rows = self._db.execute(
            "SELECT event FROM loop_events WHERE run_id = ? ORDER BY sequence", (run_id,)
        )
        return tuple(LoopEvent.model_validate_json(row[0]) for row in rows)

    def checkpoint(self, run_id: str, sequence: int | None = None) -> AgentState:
        row = self._db.execute(
            """SELECT checkpoint FROM loop_events WHERE run_id = ?
               AND (? IS NULL OR sequence = ?) ORDER BY sequence DESC LIMIT 1""",
            (run_id, sequence, sequence),
        ).fetchone()
        if row is None:
            raise KeyError(run_id)
        return AgentState.model_validate_json(row[0])
