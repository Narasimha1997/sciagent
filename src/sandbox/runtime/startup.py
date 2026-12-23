import json
import os
import random
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from environment import environment
from inspect_workspace import DIRECTORIES, inventory
from IPython.core.interactiveshell import InteractiveShell

CHANNEL = Path("/tmp/.interactive")
COMMANDS = CHANNEL / "commands"
RESULTS = CHANNEL / "results"
LIMIT = int(os.environ["TEXT_LIMIT"])
SPOOL = int(os.environ["SPOOL_LIMIT"])


class Capture:
    encoding = "utf-8"

    def __init__(self) -> None:
        self.head = ""
        self.tail = ""
        self.total = 0
        self.spool: bytearray | None = bytearray()

    def write(self, text: str) -> int:
        self.total += len(text)
        left = LIMIT - len(self.head)
        self.head += text[:left]
        self.tail = (self.tail + text[-LIMIT:])[-LIMIT:]
        if self.spool is not None:
            if len(text) > SPOOL - len(self.spool):
                self.spool = None
            else:
                self.spool.extend(text.encode("utf-8", "replace"))
                if len(self.spool) > SPOOL:
                    self.spool = None
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False

    def value(self) -> str:
        if self.total <= LIMIT:
            return self.head
        half = max(1, LIMIT // 2)
        return self.head[:half] + "\n…\n" + self.tail[-half:]


def execute(shell: Any, code: str, hidden: set[str], request_id: str) -> dict[str, Any]:
    out, err = Capture(), Capture()
    error = None
    with redirect_stdout(out), redirect_stderr(err):
        try:
            result = shell.run_cell(code, store_history=False)
            error = result.error_before_exec or result.error_in_exec
        except (SystemExit, KeyboardInterrupt) as exc:
            error = exc
        if error is not None:
            traceback.print_exception(error, file=err, limit=-8)
    truncated = out.total + err.total > LIMIT
    if out.spool is not None and err.spool is not None:
        size = len(out.spool) + len(err.spool)
        truncated |= size > int(os.environ["BYTE_LIMIT"])
        if truncated and size <= SPOOL:
            try:
                with open(f"/workspace/outputs/output-{request_id}.txt", "xb") as stream:
                    stream.write(out.spool)
                    stream.write(err.spool)
            except OSError:
                pass
    items, incomplete = inventory(shell.user_ns, hidden)
    return {
        "success": error is None,
        "stdout": out.value(),
        "stderr": err.value(),
        "error_type": type(error).__name__ if error is not None else None,
        "items": items,
        "incomplete": incomplete,
        "truncated": truncated,
    }


def main() -> None:
    for directory in DIRECTORIES:
        Path("/workspace", directory).mkdir()
    COMMANDS.mkdir(parents=True)
    RESULTS.mkdir()
    info = environment()
    if "MATH_SEED" in os.environ:
        import numpy as np
        from sage.all import set_random_seed

        seed = int(os.environ["MATH_SEED"])
        random.seed(seed)
        np.random.seed(seed)
        set_random_seed(seed)
    shell = InteractiveShell.instance()
    shell.showtraceback = lambda *args, **kwargs: None
    shell.showsyntaxerror = lambda *args, **kwargs: None
    hidden = set(shell.user_ns)
    (CHANNEL / "environment.json").write_text(json.dumps(info))
    (CHANNEL / "ready").touch()
    while True:
        command = next(COMMANDS.glob("command-*.json"), None)
        if command is None:
            time.sleep(0.025)
            continue
        payload = json.loads(command.read_text())
        command.unlink()
        request_id = payload["id"]
        result = execute(shell, payload["code"], hidden, request_id)
        result["id"] = request_id
        dest = RESULTS / f"result-{request_id}.json"
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(result))
        temp.replace(dest)


if __name__ == "__main__":
    main()
