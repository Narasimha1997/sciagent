import json
import math
import socket
from contextlib import closing, suppress
from importlib.metadata import version
from threading import Event
from typing import Any

import docker
from docker.errors import NotFound
from docker.types import LogConfig
from llm_sandbox import InteractiveSandboxSession
from llm_sandbox.exceptions import SandboxTimeoutError

from src.sandbox.backends.base import Cell
from src.sandbox.config import MIB, SandboxConfig
from src.sandbox.errors import CleanupError, SandboxError, TransferError

OWNER = "org.agent-math.sandbox"
RUN = "org.agent-math.run"
SESSION = "org.agent-math.session"
TRANSFER = ["/usr/local/bin/runtime-python", "-IS", "/opt/agent/transfer.py"]


def _read(container: Any, path: str, limit: int) -> bytes:
    stream = container.exec_run(
        [*TRANSFER, "read", path, str(limit)], stream=True, stderr=False
    )
    buffer = bytearray()
    with closing(stream.output) as chunks:
        for chunk in chunks:
            if len(buffer) + len(chunk) > limit + 3:
                raise TransferError("Transfer limit exceeded")
            buffer.extend(chunk)
    if not buffer.startswith(b"OK\0"):
        raise TransferError("Missing, unsafe or oversized file")
    return bytes(buffer[3:])


def _write(container: Any, path: str, data: bytes) -> None:
    api = container.client.api
    command = [*TRANSFER, "write", path, str(len(data))]
    request = api.exec_create(container.id, command, stdin=True, stdout=True, stderr=False)[
        "Id"
    ]
    with closing(api.exec_start(request, socket=True)) as stream:
        sock = getattr(stream, "_sock", stream)
        sock.sendall(data)
        sock.shutdown(socket.SHUT_WR)
        sock.recv(1)
    if api.exec_inspect(request)["ExitCode"] != 0:
        raise TransferError("Sandbox write failed")


class _OfflineSession(InteractiveSandboxSession):
    """Use the image's bounded IPython runner over the 0.3.46 session protocol."""

    def _bootstrap_runtime(self) -> None:
        if not self._wait_for_remote_file(self._ready_file, self.settings.timeout):
            raise TimeoutError("IPython did not become ready")
        self._runner_ready = True

    def _write_remote_command(self, remote_path: str, request_id: str, code: str) -> None:
        payload = json.dumps({"id": request_id, "code": code}).encode()
        _write(self.container, remote_path, payload)

    def _read_remote_result(self, remote_path: str) -> dict[str, Any]:
        payload: dict[str, Any] = json.loads(_read(self.container, remote_path, 2 * MIB))
        if remote_path != f"{self._results_dir}/result-{payload.pop('id')}.json":
            raise SandboxError("Wrong result ID")
        self.cell = Cell.model_validate(payload, strict=False)
        return payload


def _remove(client: Any, name: str, session_id: str) -> None:
    try:
        container = client.containers.get(name)
        if container.labels.get(OWNER) != "1" or container.labels.get(SESSION) != session_id:
            raise CleanupError(f"Unexpected ownership of container {name}")
        container.remove(force=True)
        client.containers.get(container.id)
    except NotFound:
        return
    raise CleanupError(f"Could not confirm removal of {name}")


def reconcile(active_run_ids: set[str]) -> list[str]:
    removed = []
    with closing(docker.from_env(timeout=10)) as client:
        for container in client.containers.list(all=True, filters={"label": f"{OWNER}=1"}):
            labels = container.labels
            if (
                container.id
                and RUN in labels
                and SESSION in labels
                and labels[RUN] not in active_run_ids
            ):
                _remove(client, container.id, labels[SESSION])
                removed.append(container.id)
    return removed


class LLMSandboxBackend:
    def __init__(self, config: SandboxConfig, run_id: str, session_id: str, generation: int):
        self.config = config
        self.run_id = run_id
        self.session_id = session_id
        self.name = f"agent-math-{session_id}-{generation}"
        self.retired = Event()
        self.created = Event()
        self.creation_attempted = False
        self.client: Any = None
        self.session: _OfflineSession | None = None

    def start(self) -> dict[str, object]:
        c = self.config
        try:
            self.client = docker.from_env(timeout=math.ceil(c.cleanup_timeout))
            image = self.client.images.get(c.image)
            if image.labels.get("org.agent-math.runtime") != "1" or image.attrs["Config"].get(
                "Volumes"
            ):
                raise SandboxError("Expected the local agent-math runtime without volumes")
            threads = str(max(1, math.floor(c.cpu_limit)))
            env = {
                "TEXT_LIMIT": str(min(c.max_output_chars, c.max_output_bytes)),
                "SPOOL_LIMIT": str(c.max_artifact_size_mb * MIB),
                "BYTE_LIMIT": str(c.max_output_bytes),
                "OMP_NUM_THREADS": threads,
                "OPENBLAS_NUM_THREADS": threads,
                "MKL_NUM_THREADS": threads,
                "NUMEXPR_NUM_THREADS": threads,
            }
            if c.seed is not None:
                env["MATH_SEED"] = str(c.seed)
            tmp = min(c.disk_limit_mb // 4, 256)
            if self.retired.is_set():
                raise SandboxError("Retired session")
            self.creation_attempted = True
            self.container = self.client.containers.create(
                image=image.id,
                name=self.name,
                user="1000:1000",
                network_mode="none",
                environment=env,
                use_config_proxy=False,
                init=True,
                read_only=True,
                cap_drop=["ALL"],
                security_opt=["no-new-privileges"],
                mem_limit=c.memory_limit_mb * MIB,
                memswap_limit=c.memory_limit_mb * MIB,
                nano_cpus=int(c.cpu_limit * 1e9),
                pids_limit=c.process_limit,
                log_config=LogConfig(type="none"),
                tmpfs={
                    "/workspace": f"rw,nosuid,nodev,noexec,size={c.disk_limit_mb - tmp}m,uid=1000,gid=1000,mode=0700",
                    "/tmp": f"rw,nosuid,nodev,noexec,size={tmp}m,mode=1777",
                },
                labels={OWNER: "1", RUN: self.run_id, SESSION: self.session_id},
            )
        finally:
            self.created.set()
        if self.retired.is_set():
            raise SandboxError("Retired session")
        self.container.start()
        self.session = _OfflineSession(
            client=self.client,
            container_id=self.container.id,
            workdir="/tmp",
            keep_template=True,
            skip_environment_setup=True,
            timeout=c.startup_timeout,
        )
        self.session.open()
        info = json.loads(_read(self.container, "/tmp/.interactive/environment.json", 16384))
        if info["packages"]["sagemath-standard"] != "10.7" or not info["executable"].endswith(
            "/bin/python3"
        ):
            raise SandboxError("Incorrect SageMath interpreter")
        return {
            **info,
            "image_id": image.id,
            "base": image.labels["org.agent-math.base"],
            "llm-sandbox": version("llm-sandbox"),
            "seed": c.seed,
        }

    def execute(self, code: str, timeout: float) -> Cell:
        try:
            if self.session is None:
                raise SandboxError("Session not started")
            self.session.run(code, timeout=timeout)
            return self.session.cell
        except SandboxTimeoutError as exc:
            raise TimeoutError("Cell timed out") from exc
        except Exception as exc:
            with suppress(docker.errors.DockerException):
                self.container.reload()
                if self.container.attrs["State"]["OOMKilled"]:
                    raise MemoryError("Container exceeded its memory limit") from exc
            raise

    def upload(self, path: str, data: bytes) -> None:
        _write(self.container, path, data)

    def download(self, path: str, limit: int) -> bytes:
        return _read(self.container, path, limit)

    def close(self) -> None:
        self.retired.set()
        if not self.created.wait(self.config.cleanup_timeout):
            raise CleanupError(f"Creation not resolved for {self.name}")
        if self.creation_attempted:
            with closing(
                docker.from_env(timeout=math.ceil(self.config.cleanup_timeout))
            ) as client:
                _remove(client, self.name, self.session_id)
        if self.session is not None:
            self.session.close()
        if self.client is not None:
            self.client.close()
