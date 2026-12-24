import json
import sqlite3
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from typing import Any
from uuid import uuid4

ACTIVE = ("queued", "running")
LOGIN_DAYS = 7
DEFAULT_TITLE = "New session"

Row = dict[str, Any]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _hash(token: str) -> str:
    return sha256(token.encode()).hexdigest()


class ServerStore:
    """Keep sign-ins, research sessions, uploads and the replayable event log."""

    def __init__(self, path: str | Path = ":memory:"):
        self._db = sqlite3.connect(path)
        self._db.row_factory = sqlite3.Row
        self._db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS logins (
                token TEXT PRIMARY KEY,
                expires_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS files (
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                size INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                PRIMARY KEY (session_id, name)
            );
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                run_id TEXT,
                question TEXT NOT NULL,
                options TEXT NOT NULL,
                files TEXT NOT NULL,
                status TEXT NOT NULL,
                result TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                run TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                sequence INTEGER NOT NULL,
                kind TEXT NOT NULL,
                data TEXT NOT NULL,
                PRIMARY KEY (run, sequence)
            );
        """)

    def close(self) -> None:
        self._db.close()

    def _write(self, sql: str, *values: object) -> int:
        with self._db:
            return self._db.execute(sql, values).rowcount

    def _rows(self, sql: str, *values: object) -> list[Row]:
        return [dict(row) for row in self._db.execute(sql, values)]

    # Sign-ins. Only a hash of each cookie is stored.

    def login(self) -> str:
        token = token_urlsafe(32)
        expires = datetime.now(UTC) + timedelta(days=LOGIN_DAYS)
        self._write("DELETE FROM logins WHERE expires_at < ?", _now())
        self._write("INSERT INTO logins VALUES (?, ?)", _hash(token), expires.isoformat())
        return token

    def signed_in(self, token: str) -> bool:
        return bool(
            self._rows(
                "SELECT 1 FROM logins WHERE token = ? AND expires_at > ?", _hash(token), _now()
            )
        )

    def logout(self, token: str) -> None:
        self._write("DELETE FROM logins WHERE token = ?", _hash(token))

    # Research sessions

    def create_session(self, title: str = DEFAULT_TITLE) -> Row:
        key, now = uuid4().hex, _now()
        self._write("INSERT INTO sessions VALUES (?, ?, ?, ?)", key, title, now, now)
        return self.session(key)

    def sessions(self) -> list[Row]:
        return self._rows("""
            SELECT s.*, (SELECT status FROM runs WHERE session_id = s.id
                         ORDER BY rowid DESC LIMIT 1) AS status
            FROM sessions s ORDER BY updated_at DESC, rowid DESC
        """)

    def session(self, key: str) -> Row:
        rows = self._rows("SELECT * FROM sessions WHERE id = ?", key)
        if not rows:
            raise KeyError(key)
        return rows[0]

    def rename_session(self, key: str, title: str) -> None:
        self._write("UPDATE sessions SET title = ? WHERE id = ?", title, key)

    def delete_session(self, key: str) -> None:
        self._write("DELETE FROM sessions WHERE id = ?", key)

    # Uploads

    def files(self, session: str) -> list[Row]:
        return self._rows(
            "SELECT name, size, sha256 FROM files WHERE session_id = ? ORDER BY name", session
        )

    def add_file(self, session: str, name: str, size: int, digest: str) -> None:
        self._write(
            "INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?)", session, name, size, digest
        )

    def delete_file(self, session: str, name: str) -> bool:
        return bool(
            self._write("DELETE FROM files WHERE session_id = ? AND name = ?", session, name)
        )

    # Runs

    def _run(self, row: Row) -> Row:
        for key in ("options", "files", "result"):
            row[key] = json.loads(row[key]) if row[key] else None
        return row

    def create_run(self, session: str, question: str, options: Row, files: list[Row]) -> Row:
        key, now = uuid4().hex, _now()
        title = " ".join(question.split())
        title = title if len(title) <= 70 else title[:69] + "…"
        with self._db:
            self._db.execute(
                "INSERT INTO runs VALUES (?, ?, NULL, ?, ?, ?, 'queued', NULL, ?)",
                (key, session, question, json.dumps(options), json.dumps(files), now),
            )
            self._db.execute(
                """UPDATE sessions SET updated_at = ?,
                   title = CASE WHEN title = ? THEN ? ELSE title END WHERE id = ?""",
                (now, DEFAULT_TITLE, title, session),
            )
        return self.run(key)

    def run(self, key: str) -> Row:
        rows = self._rows("SELECT * FROM runs WHERE id = ?", key)
        if not rows:
            raise KeyError(key)
        return self._run(rows[0])

    def runs(self, session: str) -> list[Row]:
        rows = self._rows("SELECT * FROM runs WHERE session_id = ? ORDER BY rowid", session)
        return [self._run(row) for row in rows]

    def attach_run(self, key: str, run_id: str) -> None:
        self._write("UPDATE runs SET run_id = ? WHERE id = ?", run_id, key)

    def set_status(self, key: str, status: str, result: str | None = None) -> None:
        self._write("UPDATE runs SET status = ?, result = ? WHERE id = ?", status, result, key)

    def interrupt_active(self) -> list[str]:
        """Mark runs left behind by a previous process. Call once at startup."""
        rows = self._rows("SELECT id FROM runs WHERE status IN (?, ?)", *ACTIVE)
        for row in rows:
            self.set_status(row["id"], "interrupted")
        return [row["id"] for row in rows]

    # Event log

    def add_event(self, run: str, kind: str, data: Row) -> None:
        self._write(
            """INSERT INTO events SELECT ?, COALESCE(MAX(sequence), 0) + 1, ?, ?
               FROM events WHERE run = ?""",
            run,
            kind,
            json.dumps(data, ensure_ascii=False),
            run,
        )

    def events(self, run: str, after: int = 0) -> list[tuple[int, str, str]]:
        rows = self._db.execute(
            """SELECT sequence, kind, data FROM events
               WHERE run = ? AND sequence > ? ORDER BY sequence""",
            (run, after),
        )
        return [tuple(row) for row in rows]
