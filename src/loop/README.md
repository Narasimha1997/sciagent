# Agent loop

`AgentLoop` runs one asynchronous CodeAct investigation per request. It builds
context from committed memory, asks for one `AgentStep`, validates it, and
dispatches one action. Progress checks and compaction run locally.

## Run with OpenAI and SageMath

From the project root, run `uv sync` and build the [sandbox image](../sandbox/README.md).
Set `OPENAI_API_KEY` and set `OPENAI_MODEL` to a model that supports
[Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs).
The caller owns the SDK client and SQLite store. The loop opens a sandbox
on the first code action and closes it when the run ends.

```python
import asyncio
import os
from pathlib import Path

from openai import AsyncOpenAI

from src.loop import AgentLoop, Budget, OpenAIModel, RunRequest
from src.memory import MemoryStore


async def main():
    Path("data").mkdir(exist_ok=True)
    async with AsyncOpenAI() as client:
        with MemoryStore("data/runs.sqlite3") as store:
            model = OpenAIModel(client, os.environ["OPENAI_MODEL"])
            loop = AgentLoop(model, store)
            request = RunRequest(
                objective="Find all real roots of x^4 - 5*x^2 + 4 and justify completeness.",
                constraints=("Use exact rational arithmetic.",),
                required_outputs=("Roots", "Completeness"),
                limits=Budget(max_model_calls=8),
            )
            result = await loop.run(request)
            print(result.model_dump_json(indent=2))


asyncio.run(main())
```

A custom model implements `async decide(context, *, max_output_tokens)` and returns
a `ModelReply` containing a typed step or an error and usage. The
[scripted tests](../../tests/test_loop.py) run offline with `uv run pytest tests/test_loop.py`.
Set `AGENT_MATH_DOCKER_TESTS=1` to include the real SageMath test.

## Live console

From the project root, run `uv run python main_test.py` with the model environment
variables above. The example streams progress to stderr and prints the final
`RunResult` as JSON on stdout. To watch the run while saving its result, use

```sh
uv run python main_test.py > result.json
```

Use `--no-stream` for JSON alone. Library callers opt in with
`AgentLoop(model, store, stream=True)`. Pass an open text file or `io.StringIO()`
as `stream` to send the same updates to another destination.

Each turn shows the model request, its public objective, the validated action,
and the committed result with its observation ID, status and duration. Search
queries, recall requests, retries, errors, artifacts and strategy changes appear
as they occur. A final summary shows the reviewed answer or partial findings,
evidence, open questions and usage.

`OpenAIModel` uses the Responses API event stream when this option is enabled.
Only the public objective is previewed during generation. The controller waits
for a complete validated step before dispatch. Custom models implementing only
`decide` display the objective once the decision arrives. Private reasoning and
raw provider events are excluded. The sandbox returns output when each cell
finishes. Long blocks are shortened for display without changing stored results.
Treat captured logs as private since they can contain code, inputs and results.

## Host options

- Pass `factory=None` to disable code execution. Supply `inputs` as host-owned
  `InputFile` objects and select them by filename in `RunRequest.input_files`.
  Code reads the selected files under `inputs/`.
- Search is disabled by default. Pass `search=provider` implementing
  `async search(query, limit)` returning a sequence of `SearchHit` objects.
  The host assigns source IDs and commits snippets with the observation.
- The [context manager](../context/README.md) handles memory recall, current
  workspace generation and compaction. Configure `context_policy` and
  `count_tokens` for your model. Reserve space for the schema and output.
- Use `on_event` for a short synchronous listener. Events are persisted before
  notification. Listener exceptions are logged without exposing their contents.
- Pass `checker(memory, answer)` to evaluate task-specific requirements. Return
  a correction string for another attempt or `None` to accept. The built-in
  review checks claim references, conflicting records, stated assumptions and
  required output labels. It cannot establish the mathematical truth of a
  free-form answer. A proposal with unresolved questions yields a partial result.

## Budgets and recovery

The defaults allow 30 iterations, 20 model requests including retries, 16 tool
calls, 16,000 generated tokens and 600 seconds. A request can lower the host
limits. Each call reserves up to 4,096 generated tokens before dispatch.
Missing usage retains the reservation and increments `usage.estimated_calls`.
Cost limits require host-supplied `LoopPolicy(pricing=Pricing(...))` with rates
in USD per million tokens. Cost estimates use a conservative input allowance
and omit provider-specific discounts. Refusals end the run immediately.

Two equivalent failures prompt a different implementation. Three repeated
actions prompt a strategy change. A further repetition ends the investigation.
Five turns without progress request replanning in the next decision. Ten
consecutive stagnant turns return partial findings. Tune these thresholds
with `LoopPolicy`. Exhaustion produces a report from stored evidence without
another model call.

Persist runs in a file-backed `MemoryStore`. Use `store.events(run_id)` for
the ordered trace, `store.checkpoint(run_id, sequence)` for controller state,
`store.load(run_id)` for working memory, and `store.observation(run_id, "obs-1")`
for a tool result. After an interruption, recreate the loop with the same
host configuration and input files and call `await loop.resume(run_id)`.
The last model reservation and elapsed wall time, including downtime, count
toward the budget. A fresh interpreter replaces prior live variables.
Uncommitted tool outcomes become unknown. Recovery never resubmits an action.

Cancelling the task returns a terminal cancelled result after cleanup. Resuming
a terminal run returns its persisted result. Keep the SQLite file and sandbox
data private because they contain task inputs, model decisions and tool outputs.
