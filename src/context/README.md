# Research context

Attach one `ContextManager` to a working memory run. Call `get_context()` before
each model decision. It returns an immutable snapshot. `as_input()` makes a fresh
list of role and content dictionaries for a model client.

This example uses a simulated observation and a real local recall.

```python
import json

from src.context import ContextManager, ContextPolicy
from src.memory import MemoryStore
from src.types.actions import AgentStep, ExecuteCode, RecallMemory
from src.types.memory import Task
from src.types.observations import Observation

with MemoryStore() as store:
    run = store.create("demo", Task(objective="Compute 7 squared"))
    policy = ContextPolicy(max_input_tokens=32_000, reserve_tokens=4_000)
    context = ContextManager(run, policy)
    initial = context.get_context()

    decision = AgentStep(action=ExecuteCode(type="execute_code", code="print(7**2)"))
    run.record(run.begin(decision), Observation(status="success", content="49"))
    current = context.get_context()
    assert current.messages[: len(initial.messages)] == initial.messages

    request = AgentStep(action=RecallMemory(type="recall_memory", ids=("obs-1",)))
    result = context.execute_recall(request)
    assert json.loads(result.content)["obs-1"]["content"] == "49"
    messages = context.get_context().as_input()
```

## Controller integration

- Pass the same run to `SandboxManager(..., memory=run)`. Replace the simulated
  `run.record(...)` line with `await sandbox.execute_step(decision)`. The sandbox
  records dispatched actions. `execute_recall` records its own step. Both apply
  the decision's memory update once. Avoid extra `begin`, `apply` or `record` calls.
- Each read appends newly committed pairs and changed memory records. Pending
  actions block reads. For strict pairing, call `context.append_decision(decision)`
  before dispatch and `context.append_observation(run.observation("obs-1"))` with
  the corresponding committed observation afterward. Staged recalls close their
  own pair. Use `discard_decision()` if dispatch failed before any memory commit.
- Supply stable `instructions` and enabled `tools` names when constructing the
  manager. The controller provides the model's output schema and dispatches
  actions. The manager makes no model requests.
- To recover after a process restart, use a file-backed `MemoryStore`, then
  `ContextManager(store.resume(run_id), policy)`. Rebuilding reads stored history.
  It never executes old code. A fresh sandbox generation invalidates live objects.

## Budgets and compaction

The default counter measures UTF-8 bytes per serialized message plus one unit
for framing. For model-specific estimates install `uv sync --extra tokenizer`
and pass `count_tokens=model_counter("gpt-4o")` from `src.context`. The tokenizer
may download its encoding on first use. `token_counter(model)` does the same and
falls back to an estimate of three bytes per token when the tokenizer is unavailable. Allow for schema, generation and request
overhead with `reserve_tokens`. Estimates exclude provider-specific billing rules.

The default budget is 32,000 units before any explicit reserve. New observations
shrink at 50% and 70% of usable capacity. At 80%, `get_context()` rebuilds from
working memory and up to five recent steps. The 90% hard limit protects headroom.
`token_usage()` measures the current conversation before automatic compaction.
`await context.compact()` forces a rebuild. `context.summary` describes the last
rebuild. If the task or mandatory research state cannot fit, the manager raises
`ContextBudgetError` and leaves stored evidence intact.

## Recall

Use IDs such as `K1`, `T1`, `obs-1`, `step-1`, `check-1`, `F1`, `S1` and
`workspace:f`. Knowledge recall includes its transitive dependencies. A query
adds case-insensitive substring matches from structured records. A query without
IDs or exact matches returns up to five records sharing at least half its words. Only live
workspace entries are available. Use original evidence IDs when making claims.

A large result returns a JSON page with `offset`, `fragment` and `next_offset`.
Repeat the same request with the next character offset until it is null.
Concatenate fragments before decoding the record JSON. Recall reads exactly
what SQLite holds. If the sandbox already shortened output, use the stored
artifact references to access its files.
