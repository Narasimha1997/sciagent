# Scientific sandbox

[Architecture](architecture.md) · [Agent loop and working memory](agent-loop.md)

Use one disposable Docker container per active computation run, managed through `llm-sandbox`. Inside the container, an IPython process keeps mathematical objects alive between cells. A search-only run allocates no container. No container or interpreter is shared across runs.

See the [implementation and run instructions](../src/sandbox/README.md) and [Docker integration tests](../tests/test_sandbox_docker.py) for the offline SageMath runtime.

## Execution contract

Expose a narrow Python interface to the controller. The adapter owns the library session and maps library-specific results and exceptions to these types.

```python
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class ExecutionResult:
    status: Literal["ok", "error", "timeout", "lost", "rejected"]
    stdout: str
    stderr: str
    elapsed_ms: int
    generation: int
    truncated: bool
    artifact_ids: tuple[str, ...] = ()


class Sandbox(Protocol):
    async def start(self) -> int: ...
    async def execute(self, code: str, *, timeout_s: float) -> ExecutionResult: ...
    async def reset(self) -> int: ...
    async def close(self) -> None: ...
```

- `start()` opens a session, verifies its interpreter, and returns a generation number. A generation identifies a single continuous lifetime of Python state within the run.
- `execute()` accepts a cell and a host-selected deadline. Run one cell at a time. Normalize display text, stdout, stderr, and exceptions. Use explicit `print` in examples so results are easy to capture.
- `reset()` destroys the old session and starts a fresh generation. Inform the controller that all variables and unexported files from the previous one are lost.
- `close()` releases all resources even after partial startup or cancellation. Calling it twice should be harmless.

Use [InteractiveSandboxSession](https://vndee.github.io/llm-sandbox/api-reference/) for Python state across calls. The standard session starts a fresh execution context on each call. Keep blocking library operations off the host event loop with a dedicated worker. A timeout on the awaiting coroutine alone does not stop work in that worker. The host must retain an independent way to terminate the container.

## Build the image

| Component | Purpose |
| --- | --- |
| Python, IPython, SageMath | Long-lived interpreter, exact rings, algebraic objects, and symbolic computations |
| NumPy, SciPy | Arrays, linear algebra, integration, optimization, and numerical methods |
| SymPy, mpmath | Symbolic work and arbitrary-precision numerical evaluation |
| Matplotlib | Headless figures saved to the artifact export directory |
| `z3-solver` | Constraint checks within a specified model |

Start with a SageMath-capable environment. Install the remaining dependencies into **the interpreter that the session will actually launch**. Reuse compatible packages already included with SageMath. Pin and record the resolved environment, base image digest, and host library version. The host and sandbox can use different Python versions.

1. During the build, inspect the executable path and package versions. Confirm that the chosen Python imports `sage.all`, `IPython`, `numpy`, `scipy`, `sympy`, `mpmath`, `matplotlib`, and `z3`. Set a noninteractive Matplotlib backend such as `Agg`.
2. Point the adapter at the custom image and use the library's [custom environment settings](https://vndee.github.io/llm-sandbox/configuration/) to prevent creation of an unrelated Python environment. Verify the actual executable selected inside the live session. A passing image build alone is insufficient.
3. Preinstall IPython and make the correct pip executable available. The [interactive session implementation](https://github.com/vndee/llm-sandbox/blob/main/llm_sandbox/interactive.py) includes a dependency installation step during startup. Check this behavior in the pinned release. Ensure the requirement can be satisfied locally, using a local wheel directory if necessary.
4. Test startup as the intended unprivileged user with networking disabled. Confirm that temporary files, IPython caches, and the library's command and result directories are writable. Keep the package environment immutable to the execution user where possible.
5. Run the two cells below through the real adapter. If imports or offline startup fail, fix the interpreter path or image contents before accepting the image. Never fall back to executing the cell on the host.

### Python and SageMath syntax

Use ordinary Python with explicit imports from `sage.all`. This keeps NumPy, SymPy, and SageMath names distinct. Sage's interactive preparser has different syntax and literal behavior. Use `**` for exponentiation, `QQ(1) / 3` for an exact rational, and Python constructors for polynomial rings. The [SageMath tutorial](https://doc.sagemath.org/html/en/tutorial/programming.html) shows Sage and Python forms side by side.

### Two-cell acceptance test

In a fresh session, send this first cell.

```python
from sage.all import PolynomialRing, QQ

ring = PolynomialRing(QQ, "x")
x = ring.gen()
f = x**4 - 5*x**2 + 4
print(f.factor())
```

Send the next cell to the same session without repeating the imports or definitions.

```python
candidates = [QQ(n) for n in (-2, -1, 1, 2)]
residuals = [f(n) for n in candidates]
print(residuals, len(set(candidates)), f.degree())
assert all(value == 0 for value in residuals)
assert len(set(candidates)) == f.degree() == 4
```

Expect four linear factors in any order and then `[0, 0, 0, 0] 4 4`. The checks exercise exact arithmetic, the interpreter's persistence, and output capture. After a reset, `print(f)` should raise `NameError`. A separate run should also have no access to `f`.

## Isolation and limits

Generated code and everything it writes are untrusted. The host controls Docker. The model cannot supply image names, mounts, runtime options, package lists, or credentials. The library's [security checks](https://vndee.github.io/llm-sandbox/security/) are advisory. Enforce restrictions through the runtime and host.

| Boundary | Proposed local policy | Verify by |
| --- | --- | --- |
| Network | Docker [none network driver](https://docs.docker.com/engine/network/drivers/none/). Keep search and API clients on the host. | Inspect the network mode and test that a controlled external endpoint is unreachable. |
| Privileges | Unprivileged execution user, no privileged mode, minimal capabilities, no privilege escalation, runtime syscall filtering | Inspect effective user and runtime configuration. |
| Files | Private workspace and temporary storage. No host project mounts, Docker socket, or host secrets. | Check mounts and confirm a synthetic host-only marker is absent. |
| Compute | Start with 2 CPUs, 4 GiB RAM, and 128 processes per container. Limit native math library threads to the CPU allocation. | Inspect applied [Docker resource constraints](https://docs.docker.com/engine/containers/resource_constraints/) and test controlled exhaustion. |
| Output | Start with 32 KiB of combined text per observation and 50 MiB of accepted artifacts per run. | Exercise oversized output. Confirm truncation and refusal of excess files. |
| Lifetime | Per-cell and run deadlines plus cleanup on exit | Verify the container is gone after completion, cancellation, and timeout. |

These limits are initial tuning values. Measure SageMath startup, memory demand, and legitimate output sizes before increasing them. A text limit applied after the library has buffered a large result protects the prompt only. Bound worker memory, container logs, storage, and transfers independently. Assess stronger isolation before accepting hostile multi-tenant workloads. Containers share the host kernel.

## Artifact handling

Let code save figures and tables to a designated export directory. At the end of a cell the adapter collects only approved regular files within that directory. Validate paths and file types, reject links and traversal, and enforce file count and size limits during transfer. Treat filenames and content as untrusted, including archive entries. Avoid loading Python pickles or executing exported files on the host.

The host assigns an artifact ID, stores bytes outside the container, and records the originating run, action, generation, media type, and byte count. Send only metadata and a bounded preview to the model. Preserve exported artifacts across resets. A fresh session receives a previous file only through an explicit, validated input copy.

## Timeouts and state loss

A normal Python exception can leave a partially modified namespace. Keep it available for inspection and report the traceback. A timeout or lost connection creates uncertainty about whether a cell is still running.

1. Stop dispatching to that generation. Report the timeout or loss against the original action.
2. Terminate the container independently of the blocked worker. Ignore late results from the retired generation.
3. Confirm cleanup. If cleanup cannot be confirmed, stop the run and surface the orphaned resource for host-side cleanup.
4. If budget permits, start a clean generation and record a state-loss observation. The next decision can reconstruct required objects from the saved inputs and prior code.

Tag managed containers with a project label and run ID. On process restart, reconcile only containers owned by this application whose runs are no longer active. Replaying a checkpoint must never silently rerun pending cells.

## Integration test matrix

| Scenario | Expected behavior |
| --- | --- |
| Cold start without internet | Environment loads with the intended interpreter and all packages available. |
| Two-cell polynomial calculation | Exact residuals and degree match. The generation remains constant. |
| Mixed numerical and symbolic work | NumPy and SageMath imports coexist. Explicit conversions preserve intended precision. |
| Failed cell after assignment | Observation includes an exception and warns that previous writes may persist. |
| Timeout or cancellation | Container is removed. A late response cannot update a new session. |
| Independent runs and reset | Python variables and private files do not cross session boundaries. |
| Figure export and oversized output | A valid PNG survives teardown. Oversized text is marked truncated and excess files are rejected. |
| Invalid or missing image | Startup fails visibly with no host execution fallback. |
