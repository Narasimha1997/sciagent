import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from uuid import uuid4

from src.sandbox.config import MIB, SandboxConfig
from src.sandbox.errors import TransferError
from src.types.sandbox import Artifact, InputFile

TYPES = {
    ".png": "image/png",
    ".pdf": "application/pdf",
    ".npy": "application/x-npy",
    ".csv": "text/csv",
    ".txt": "text/plain",
    ".json": "application/json",
    ".md": "text/markdown",
    ".py": "text/x-python",
}
MAGIC = {".png": b"\x89PNG\r\n\x1a\n", ".pdf": b"%PDF-", ".npy": b"\x93NUMPY"}


def filename(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,199}", name):
        raise TransferError("Invalid filename")
    if PurePosixPath(name).suffix.lower() not in TYPES:
        raise TransferError("Unsupported file format")
    return name


def export_name(path: str) -> str:
    parent, _, name = path.rpartition("/")
    if parent not in {"/workspace/outputs", "/workspace/plots"}:
        raise TransferError("Only direct files in outputs or plots can be exported")
    return filename(name)


def validate_file(name: str, data: bytes) -> None:
    suffix = PurePosixPath(filename(name)).suffix.lower()
    if suffix in MAGIC:
        if not data.startswith(MAGIC[suffix]):
            raise TransferError("Unexpected binary file signature")
    elif b"\x00" in data:
        raise TransferError("Binary content in text file")
    else:
        try:
            data.decode("utf-8")
        except UnicodeError as exc:
            raise TransferError("Expected UTF-8 text") from exc


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(uuid4().hex)
    try:
        with tmp.open("xb") as out:
            out.write(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class RunFiles:
    def __init__(self, config: SandboxConfig, run_id: str):
        self.config = config
        self.run_id = run_id
        self.root = config.storage_root / hashlib.sha256(run_id.encode()).hexdigest()
        self.directory = self.root / "artifacts"
        self.inputs: dict[str, bytes] = {}
        self.artifacts: dict[str, Artifact] = {}
        for path in self.directory.glob("*.json"):
            item = Artifact.model_validate_json(path.read_bytes())
            self.artifacts[item.id] = item
        self.total = sum(a.size_bytes for a in self.artifacts.values())

    def event(self, kind: str, **data: object) -> None:
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.root / "sandbox.jsonl").open("a", encoding="utf-8") as out:
            out.write(
                json.dumps({"event": kind, "timestamp": datetime.now(UTC).isoformat(), **data})
                + "\n"
            )

    def stage(self, item: InputFile) -> None:
        validate_file(item.filename, item.data)
        if len(item.data) > self.config.max_artifact_size_mb * MIB:
            raise TransferError("Input too large")
        inputs = {**self.inputs, item.filename: item.data}
        if (
            len(inputs) > self.config.max_artifacts
            or sum(map(len, inputs.values())) > self.config.max_total_artifact_size_mb * MIB
        ):
            raise TransferError("Input quota exceeded")
        digest = hashlib.sha256(item.data).hexdigest()
        _write(self.root / "inputs" / digest, item.data)
        self.event("input", name=item.filename, sha256=digest)
        self.inputs = inputs

    def limit(self) -> int:
        if len(self.artifacts) >= self.config.max_artifacts:
            raise TransferError("Artifact count limit reached")
        return min(
            self.config.max_artifact_size_mb * MIB,
            self.config.max_total_artifact_size_mb * MIB - self.total,
        )

    def save(self, path: str, data: bytes, execution_id: str, generation: int) -> Artifact:
        name = export_name(path)
        if len(data) > self.limit():
            raise TransferError("Artifact size limit exceeded")
        validate_file(name, data)
        digest = hashlib.sha256(data).hexdigest()
        key = uuid4().hex
        item = Artifact(
            id=key,
            run_id=self.run_id,
            execution_id=execution_id,
            generation=generation,
            filename=name,
            mime_type=TYPES[PurePosixPath(name).suffix.lower()],
            size_bytes=len(data),
            storage_key=f"artifacts/{key}",
            created_at=datetime.now(UTC),
            sha256=digest,
        )
        _write(self.root / item.storage_key, data)
        _write(self.directory / f"{key}.json", item.model_dump_json().encode())
        self.total += len(data)
        self.artifacts[key] = item
        return item
