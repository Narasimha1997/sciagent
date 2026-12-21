
---
# 1. High-level architecture

```text
                     Agent Loop
                         │
                         ▼
                  Sandbox Manager
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
      Execution       Workspace      Artifact
      Controller      Inspector      Manager
          │              │              │
          └──────────────┼──────────────┘
                         │
                         ▼
                  Sandbox Backend
                  (llm-sandbox)
                         │
                         ▼
    ┌──────────────────────────────────────────┐
    │            Docker Container              │
    │                                          │
    │        Persistent IPython Session        │
    │                                          │
    │   ┌──────────────┐  ┌─────────────────┐  │
    │   │ Scientific   │  │ Mathematical    │  │
    │   │ Computing    │  │ Computing       │  │
    │   │              │  │                 │  │
    │   │ NumPy        │  │ SageMath        │  │
    │   │ SciPy        │  │ SymPy           │  │
    │   │ Matplotlib   │  │ mpmath          │  │
    │   │              │  │ Z3              │  │
    │   └──────────────┘  └─────────────────┘  │
    │                                          │
    │            Private Filesystem            │
    └──────────────────────────────────────────┘
```

The agent loop only interacts with the `SandboxManager`. Everything related to Docker, IPython, and `llm-sandbox` remains encapsulated.

## 2. Sandbox components

| Component | Responsibility |
|---|---|
| `SandboxManager` | Session lifecycle and coordination |
| `SandboxBackend` | Abstract interface to the execution runtime |
| `LLMSandboxBackend` | Actual `llm-sandbox` integration |
| `ExecutionController` | Timeouts, execution ordering, output limits |
| `WorkspaceInspector` | Variables, functions, imports, and file inventory |
| `ArtifactManager` | Extract plots, datasets, and generated files |
| `SandboxConfig` | Resource limits, image, and execution policies |
| `ExecutionHistory` | Reproducible record of executed code |

I'd keep these as lightweight Python components. They don't need to be independent services.

---

# 3. Sandbox lifecycle

I'd use **one sandbox per research run**, with lazy initialization.

```text
          Agent Run Started
                  │
                  ▼
           Sandbox Pending
                  │
          First Code Action
                  │
                  ▼
          Create Container
                  │
                  ▼
          Start Interpreter
                  │
                  ▼
          Validate Environment
                  │
                  ▼
             ┌── Ready ◄───────────┐
             │                     │
             ▼                     │
          Execute Code             │
             │                     │
             ▼                     │
          Collect Results          │
             │                     │
             ▼                     │
          Update Workspace ────────┘
             │
        Run Completed
             │
             ▼
          Export Artifacts
             │
             ▼
          Destroy Container
```

This avoids launching a potentially heavy SageMath environment for questions that only require web search or reasoning.

### Session states

```python
class SandboxStatus(StrEnum):
    PENDING = "pending"
    STARTING = "starting"
    READY = "ready"
    EXECUTING = "executing"
    RESETTING = "resetting"
    FAILED = "failed"
    CLOSED = "closed"
```

### Session metadata

```python
class SandboxState(BaseModel):
    session_id: str
    run_id: str

    status: SandboxStatus
    generation: int = 0

    execution_count: int = 0
    failure_count: int = 0

    created_at: datetime
    last_used_at: datetime | None = None
```

The `generation` field is particularly important. Whenever the interpreter is recreated, the generation increments, allowing working memory to invalidate references to objects that no longer exist.

---

# 4. Sandbox interface

I'd define our own interface before integrating `llm-sandbox`.

```python
from typing import Protocol


class SandboxBackend(Protocol):

    async def start(self) -> None:
        ...

    async def execute(
        self,
        code: str,
        timeout: float,
    ) -> ExecutionResult:
        ...

    async def inspect(self) -> WorkspaceSnapshot:
        ...

    async def upload(
        self,
        file: InputFile,
    ) -> None:
        ...

    async def download(
        self,
        path: str,
    ) -> Artifact:
        ...

    async def reset(self) -> None:
        ...

    async def close(self) -> None:
        ...
```

The initial implementation would use `llm-sandbox`.

```text
                SandboxBackend
                       │
         ┌─────────────┼─────────────┐
         ▼             ▼             ▼
    LLMSandbox     RemoteSandbox  MockSandbox
      Backend         Backend       Backend
       (MVP)          (later)       (tests)
```

This gives us flexibility to introduce remote execution, stronger isolation, or specialized computing environments later.

# 5. Persistent execution

I'd use `InteractiveSandboxSession` from `llm-sandbox`.

It maintains a persistent IPython interpreter across execution calls. [Documentation](https://vndee.github.io/llm-sandbox/api-reference/)

This is essential for the CodeAct pattern.

### Iteration 1

```python
from sage.all import matrix, QQ

A = matrix(QQ, [
    [4, 2],
    [1, 3]
])

print(A)
```

### Iteration 2

```python
eigenvalues = A.eigenvalues()

print(eigenvalues)
```

### Iteration 3

```python
print(A.det())
print(A.trace())
```

### Iteration 4

```python
from sage.all import prod

assert prod(eigenvalues) == A.det()
assert sum(eigenvalues) == A.trace()
```

Each iteration builds on previous computations.

The agent can progressively develop complex programs, define reusable functions, and explore intermediate mathematical results without repeatedly reconstructing the environment.

### Implementation considerations

`llm-sandbox` exposes synchronous execution methods, while our agent loop is asynchronous.

I'd wrap blocking operations in a dedicated worker and serialize requests against each session.

Conceptually:

```python
class LLMSandboxBackend:
    def __init__(self, config: SandboxConfig):
        self.config = config
        self.session = None
        self.lock = asyncio.Lock()

    async def execute(
        self,
        code: str,
        timeout: float,
    ) -> ExecutionResult:

        async with self.lock:
            result = await asyncio.to_thread(
                self.session.run,
                code,
                timeout=timeout,
            )

            return self.normalize(result)
```

This is the basic execution path. The actual implementation also needs an independent host-side watchdog that can terminate the container if execution becomes unresponsive.

---

# 6. Execution results

I'd make execution results structured and considerably richer than stdout and stderr.

```python
class ExecutionStatus(StrEnum):
    SUCCESS = "success"
    ERROR = "error"
    TIMEOUT = "timeout"
    MEMORY_EXCEEDED = "memory_exceeded"
    SESSION_LOST = "session_lost"
    REJECTED = "rejected"
```

```python
class ExecutionResult(BaseModel):
    execution_id: str
    session_id: str
    generation: int

    status: ExecutionStatus

    stdout: str
    stderr: str

    error_type: str | None = None
    traceback: str | None = None

    duration_ms: int
    memory_usage_mb: float | None = None

    artifacts: list[Artifact] = Field(
        default_factory=list
    )

    workspace_delta: WorkspaceDelta | None = None

    truncated: bool = False
```

Example result:

```json
{
  "execution_id": "exec_12",
  "session_id": "session_1",
  "generation": 1,
  "status": "success",
  "stdout": "[5, 2]",
  "stderr": "",
  "duration_ms": 124,
  "artifacts": [],
  "workspace_delta": {
    "created": ["eigenvalues"],
    "modified": [],
    "deleted": []
  },
  "truncated": false
}
```

This makes execution results useful to both the LLM and the rest of the system.

| Consumer | Information needed |
|---|---|
| LLM | Output, errors, relevant workspace changes |
| Working memory | Variables, artifacts, computational evidence |
| Evaluator | Execution status and repeated failures |
| Budget manager | Execution duration and resource usage |
| Verification engine | Original code, inputs, outputs |
| UI | Results, plots, files |

---

# 7. Workspace inspection — a capability I'd prioritize

I think this could be one of the most useful features of our sandbox.

The agent should have access to a compact representation of its current computational environment.

Imagine an investigation that has already completed 40 iterations. The sandbox might contain:

```text
Variables
─────────────────────────────────────────
A          SageMath Matrix      500 × 500
B          NumPy ndarray        500 × 500
eig        list                 500 items
f          Polynomial           degree 12
roots      list                 12 items

Functions
─────────────────────────────────────────
calculate_residual(A, x)
verify_solution(x)
generate_samples(n)

Imports
─────────────────────────────────────────
numpy as np
sympy as sp
matplotlib.pyplot as plt
sage.all

Files
─────────────────────────────────────────
results.csv                     124 KB
distribution.png                 82 KB
```

The agent can use these objects without their entire contents occupying the context window.

## Workspace schema

```python
class VariableInfo(BaseModel):
    name: str
    type_name: str

    shape: list[int] | None = None
    length: int | None = None
    preview: str | None = None

    last_updated_step: int
    generation: int
```

```python
class WorkspaceSnapshot(BaseModel):
    generation: int

    variables: dict[str, VariableInfo]
    functions: list[str]
    imports: list[str]
    files: list[FileInfo]
```

### Incremental workspace updates

Sending the entire inventory after every execution would be wasteful.

I'd maintain a workspace snapshot and return changes where detectable.

```python
class WorkspaceDelta(BaseModel):
    created: list[str]
    modified: list[str]
    deleted: list[str]
```

```text
Before execution
    A, B, f

After execution
    A, B, f, roots

Workspace delta
    + roots
```

For the MVP, I'd use lightweight inspection of namespace names, basic types, and known array shapes. Reliable detection of in-place mutations is considerably harder, so changes should be treated as best-effort metadata.

Avoid blindly calling `repr()` on arbitrary objects, since that can be expensive or execute user-defined behavior.

### Interaction with working memory

```text
           Sandbox Interpreter
                    │
                    ▼
           Workspace Inspector
                    │
                    ▼
            Workspace Delta
                    │
                    ▼
             Working Memory
                    │
                    ▼
             Context Builder
```

The sandbox remains the authoritative source for live computational objects. Working memory maintains an index of those objects.

---

# 8. Filesystem architecture

I'd provide a conventional directory structure inside the sandbox.

```text
/workspace/
├── inputs/
├── scripts/
├── data/
├── outputs/
├── plots/
└── tmp/
```

| Directory | Purpose |
|---|---|
| `inputs/` | User-supplied files and datasets |
| `scripts/` | Generated reusable Python scripts |
| `data/` | Intermediate computational data |
| `outputs/` | Final results intended for export |
| `plots/` | Generated figures and visualizations |
| `tmp/` | Temporary computation files |

The agent would be informed about these conventions through its system prompt.

For example:

```python
import matplotlib.pyplot as plt

plt.plot(x, y)
plt.savefig("/workspace/plots/result.png")
plt.close()
```

The artifact manager detects the generated plot and exports it to host-managed storage.

## Artifact representation

```python
class Artifact(BaseModel):
    id: str
    execution_id: str

    filename: str
    mime_type: str
    size_bytes: int

    storage_key: str
    created_at: datetime
```

I'd support these formats initially:

- PNG
- CSV
- JSON
- TXT
- Markdown
- Python scripts
- PDF
- NumPy arrays

Artifact extraction should validate paths, reject links and unsafe file entries, and enforce size limits before accepting files. Exported code and serialized data remain untrusted.

---

# 9. Scientific computing environment

For our current scope, I'd maintain a single custom Docker image.

```text
agent-math-sandbox
│
├── Runtime
│   ├── Python
│   ├── IPython
│   └── pip
│
├── Numerical Computing
│   ├── NumPy
│   ├── SciPy
│   └── mpmath
│
├── Symbolic Computing
│   ├── SymPy
│   └── SageMath
│
├── Constraint Solving
│   └── z3-solver
│
└── Visualization
    └── Matplotlib
```

I'd start with a SageMath-capable base environment and install any missing dependencies into its Python interpreter.

### One important detail about SageMath

SageMath provides its own syntax and preparsing capabilities, which differ from ordinary Python.

For example, Sage syntax supports:

```python
R.<x> = PolynomialRing(QQ)
```

In our standard IPython execution environment, the agent should instead generate:

```python
from sage.all import PolynomialRing, QQ

R = PolynomialRing(QQ, "x")
x = R.gen()
```

I'd standardize on **ordinary Python syntax with explicit SageMath imports**.

This avoids maintaining two separate interpreters and makes interoperability with NumPy, SciPy, and SymPy easier.

The main integration test is ensuring that `llm-sandbox` launches the correct Python interpreter with SageMath available. Its [interactive session implementation](https://github.com/vndee/llm-sandbox/blob/main/llm_sandbox/interactive.py) also performs an IPython dependency installation step during startup, which we'll need to accommodate in an offline environment.

---

# 10. Resource management

I'd introduce a configurable resource policy.

```python
class SandboxConfig(BaseModel):
    image: str = "agent-math-sandbox"

    cpu_limit: float = 2.0
    memory_limit_mb: int = 4096
    disk_limit_mb: int = 2048
    process_limit: int = 128

    execution_timeout: int = 60
    startup_timeout: int = 120
    idle_timeout: int = 600

    max_output_chars: int = 16000
    max_artifact_size_mb: int = 20
    max_total_artifact_size_mb: int = 50

    network_enabled: bool = False
```

These would be initial settings to benchmark, particularly because SageMath can have significant memory and startup requirements. Each limit needs an actual enforcement mechanism in the runtime or host.

### Different execution profiles

Eventually, the agent could request different computation profiles.

| Profile | CPU | Memory | Execution timeout |
|---|---:|---:|---:|
| Quick | 1 core | 1 GB | 10 seconds |
| Standard | 2 cores | 4 GB | 60 seconds |
| Intensive | 4 cores | 8 GB | 300 seconds |

The host would approve resource allocations according to the configured budget.

I'd start with only the standard profile.

## Output management

This is particularly important for LLM agents.

A single accidental operation such as:

```python
print(list(range(1_000_000)))
```

could produce an enormous observation.

I'd support:

- Maximum output size.
- Head and tail truncation.
- Full output storage as an artifact when appropriate and within limits.
- Explicit truncation metadata.
- Bounded output collection at the execution layer.

Example:

```text
Execution successful.

Output:
[0, 1, 2, 3, 4, ...]

... 7,880,000 characters omitted ...

[..., 999997, 999998, 999999]

Output truncated.
Artifact: output_18.txt
```

This protects the context window while preserving useful results when possible.

---

# 11. Error recovery

I'd categorize execution failures according to whether the interpreter remains usable.

| Failure | Recovery | Preserve session? |
|---|---|---|
| SyntaxError | Return error to agent | Yes |
| NameError | Return error to agent | Yes |
| ValueError | Return error to agent | Yes |
| AssertionError | Return failed check | Yes |
| Missing dependency | Report unavailable package | Yes |
| Execution timeout | Terminate and recreate session | No |
| Out of memory | Recreate session | No |
| Interpreter crash | Recreate session | No |
| Container failure | Recreate container | No |

An ordinary Python exception can still leave partially modified state, which the agent should be informed about.

## Recovery flow

```text
            Execution Failure
                    │
             Session healthy?
              /           \\
            Yes            No
             │              │
       Return error    Destroy session
                            │
                      Start new session
                            │
                    Increment generation
                            │
                   Invalidate workspace
                            │
                    Restore input files
                            │
                     Notify agent
```

For the first version, I'd let the agent reconstruct its necessary computations from execution history following a reset.

Automatically replaying arbitrary generated code can duplicate side effects and produce inconsistent results.

---

# 12. Checkpointing and reproducibility

This is particularly interesting for scientific research.

There are three possible approaches.

| Approach | Advantages | Limitations |
|---|---|---|
| Execution history replay | Simple, inspectable, portable | Expensive computations, nondeterminism |
| Object serialization | Can preserve expensive intermediate results | Some objects cannot be serialized safely |
| Full runtime snapshot | Potentially preserves complete execution state | Infrastructure complexity and portability |

I'd start with **execution history and explicitly exported computational artifacts**.

```text
runs/
└── run_001/
    ├── state.json
    ├── environment.json
    ├── executions/
    │   ├── 001.py
    │   ├── 002.py
    │   └── 003.py
    ├── observations/
    │   ├── 001.json
    │   ├── 002.json
    │   └── 003.json
    └── artifacts/
        ├── results.csv
        └── plot.png
```

The execution and observation files can be generated from the authoritative SQLite event store whenever we want to export a research run.

Record the following metadata:

- Docker image digest.
- Python version.
- Library versions.
- Executed code.
- Original input files.
- Random seeds when applicable.
- Execution order.
- Session resets.
- Execution results.

This would eventually allow us to generate a reproducible Python script or Jupyter notebook from an investigation.

I'd avoid automatically loading arbitrary pickle files into the host process.

---

# 13. Security architecture

Since the agent can consume content from the internet and generate executable code, we should assume generated code is untrusted.

```text
┌──────────────── Host ─────────────────┐
│                                       │
│  OpenAI Client                        │
│  API Credentials                      │
│  Web Search                           │
│  Working Memory                       │
│  Persistent Storage                   │
│                                       │
│         Sandbox Manager               │
│                │                      │
└────────────────┼──────────────────────┘
                 │
         Controlled interface
                 │
┌────────────────┼──────────────────────┐
│                ▼                      │
│          Docker Container             │
│                                       │
│  Generated Python Code                │
│  Scientific Libraries                 │
│  Private Filesystem                   │
│                                       │
│  ✗ External network access            │
│  ✗ API credentials                    │
│  ✗ Docker socket                      │
│  ✗ Host project directory             │
│  ✗ Privileged execution               │
└───────────────────────────────────────┘
```

I'd enforce:

- Disabled external networking.
- Non-root execution.
- No privileged container mode.
- Minimal Linux capabilities.
- CPU, memory, process and storage limits.
- No unnecessary host directory mounts.
- Preinstalled dependencies.
- Restricted artifact transfers.
- Container destruction after each research session.

`llm-sandbox` provides advisory code security policies, while container-level restrictions provide the actual runtime controls. [Security documentation](https://vndee.github.io/llm-sandbox/security/)

For a hosted multi-user application, I'd evaluate stronger isolation through gVisor or microVMs before deployment.

### How does the agent access internet data?

Through the controller.

```text
Agent
  │
  ├── WebSearch ──► Host web tool
  │                       │
  │                  Retrieved data
  │                       │
  └── ExecuteCode ◄── Validated input file
```

This keeps the sandbox offline while allowing it to analyze research papers, datasets, and other web-sourced information.

---

# 14. How should the LLM interact with the sandbox?

I'd expose very few actions directly to the model.

### Initial actions

```python
class ExecuteCode(BaseModel):
    type: Literal["execute_code"]
    code: str
```

```python
class InspectWorkspace(BaseModel):
    type: Literal["inspect_workspace"]
    names: list[str]
```

```python
class ResetSandbox(BaseModel):
    type: Literal["reset_sandbox"]
    reason: str
```

The controller would validate reset requests because they discard live computational state.

Most other operations can happen automatically or through ordinary Python code.

| Operation | How it's handled |
|---|---|
| Execute mathematics | `ExecuteCode` |
| Read available files | Python |
| Write files | Python |
| Create plots | Python |
| Inspect specific objects | Python or `InspectWorkspace` |
| Export artifacts | Automatic |
| Record execution history | Automatic |
| Update workspace inventory | Automatic |
| Recover crashed session | Automatic |
| Install dependencies | Disabled initially |

In fact, for the very first implementation, **`ExecuteCode` alone would be sufficient**.

Workspace inspection can initially happen automatically after execution.

---

# 15. Proposed directory structure

```text
src/
└── sandbox/
    ├── __init__.py
    ├── manager.py
    ├── config.py
    ├── execution.py
    ├── workspace.py
    ├── artifacts.py
    ├── errors.py
    │
    ├── backends/
    │   ├── __init__.py
    │   ├── base.py
    │   ├── llm_sandbox.py
    │   └── mock.py
    │
    └── runtime/
        ├── Dockerfile
        ├── requirements.txt
        ├── startup.py
        └── inspect_workspace.py
```

Shared Pydantic models would remain under:

```text
src/types/
├── sandbox.py
├── execution.py
├── artifacts.py
└── workspace.py
```

## 16. What I'd implement for the MVP

| Capability | Priority |
|---|---|
| Custom SageMath Docker image | P0 |
| `llm-sandbox` backend | P0 |
| Persistent IPython interpreter | P0 |
| Async execution wrapper | P0 |
| Structured execution results | P0 |
| Execution timeout and resource limits | P0 |
| Output truncation | P0 |
| Execution history | P0 |
| Session reset and cleanup | P0 |
| Workspace inspection | P1 |
| Artifact extraction | P1 |
| Automatic crash recovery | P1 |
| Reproducibility exports | P1 |
| Runtime snapshots | P2 |
| Container pooling | P2 |
| Parallel execution environments | P2 |
| Remote execution | P2 |

---

## One future capability I'd design for — branching

Imagine the agent has completed 20 iterations and has a collection of useful intermediate mathematical objects.

It now wants to explore three alternative solution strategies.

```text
                  Sandbox State
                   Iteration 20
                        │
          ┌─────────────┼─────────────┐
          ▼             ▼             ▼
       Branch A      Branch B      Branch C
       Symbolic      Numerical     Geometric
       approach      approach      approach
          │             │             │
          ▼             ▼             ▼
       Result A      Result B      Result C
          │             │             │
          └─────────────┼─────────────┘
                        ▼
                Compare and Verify
```

This could become particularly valuable for mathematical research, independent verification, and exploring competing hypotheses.

We don't need to implement branching now. Preserving execution history, environment metadata, explicit artifacts, and a clean sandbox interface would give us a foundation for it.

**My recommendation is to treat the sandbox as a persistent, disposable scientific workstation owned by a research run.** The agent can freely experiment inside it, while the controller preserves the useful knowledge, evidence, and artifacts outside it.