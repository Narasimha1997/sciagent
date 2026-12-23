# Per-run working memory

Use Python 3.11 or newer. Run `uv sync` and `uv run pytest` from the project root.

For the agent loop, attach the [context manager](../context/README.md) to the same
run for incremental conversation updates, recall and automatic compaction.

```python
from src.memory import ContextBuilder, MemoryStore
from src.types.actions import AgentStep, ExecuteCode
from src.types.memory import KnowledgeDraft, MemoryUpdate, Task
from src.types.observations import Observation

with MemoryStore("runs.sqlite3") as store:
    run = store.create("example", Task(objective="Compute 7 squared"))
    decision = AgentStep(action=ExecuteCode(type="execute_code", code="print(7**2)"))
    step_id = run.begin(decision)
    result = Observation(status="success", content="49")
    step = run.record(step_id, result)
    finding = KnowledgeDraft(statement="7 squared is 49", evidence_ids=(step.observation_id,))
    run.apply(MemoryUpdate(new_knowledge=(finding,)))
    print(ContextBuilder().build(run, max_tokens=2000))
```

The example supplies a simulated tool result. In the loop, pass the parsed decision to
`begin` once before dispatch. It validates and commits the attached memory update
and pending action together. Use `apply` for a separate update only.
Call `record` with the returned step ID, observation, token counts and any workspace
changes. Pass `session_lost=True` if execution destroyed the interpreter.

- `run.state` gives a snapshot. Use `run.observation("obs-1")` for the original result.
  IDs are local to the run. Evidence references must identify a successful observation
  or a source registered with `run.add_source`.
- `run.verify` records a controller-provided check. A passed check supports the claim
  within the scope of that check. Conflicting outcomes mark it disputed.
- `store.load(run_id)` inspects a checkpoint. `store.resume(run_id)` takes over a run
  with a fresh sandbox generation. It marks any pending result unknown, invalidates
  live objects, and rejects further commits by the previous writer.
- `MemoryStore()` uses an ephemeral SQLite database. Pass a file path for persistence.
- `ContextBuilder` renders newline-delimited JSON for recall or context reconstruction.
  Its default budget counts UTF-8 bytes conservatively. Pass
  `count_tokens=lambda text: len(tokenizer.encode(text))` for model-specific accounting.
  The task, active subtask and explicit references must fit. Optional entries can be
  shortened or skipped. The stored history stays intact.
