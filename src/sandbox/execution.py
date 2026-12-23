from src.sandbox.config import SandboxConfig


def _clip(value: str, chars: int, size: int) -> str:
    if len(value) <= chars and len(value.encode("utf-8")) <= size:
        return value
    if min(chars, size) < 7:
        return value[:chars].encode()[:size].decode(errors="ignore")
    n, b = (chars - 3) // 2, (size - 5) // 2
    head = value[:n].encode()[:b].decode(errors="ignore")
    tail = value[-n:].encode()[-b:].decode(errors="ignore")
    return head + "\n…\n" + tail


def bounded_text(stdout: str, stderr: str, config: SandboxConfig) -> tuple[str, str, bool]:
    size, chars = config.max_output_bytes, config.max_output_chars
    err = _clip(stderr, chars, size)
    out = _clip(stdout, chars - len(err), size - len(err.encode()))
    return out, err, out != stdout or err != stderr
