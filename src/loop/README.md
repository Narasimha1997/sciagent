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
variables above. The default example uses DDGS to find Lamport's logical clocks paper,
reads the PDF and tests the clock condition on a recorded execution in the SageMath sandbox.
The host checks the answer against its own calculation and lists the features exercised.
It streams progress to stderr and prints the final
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
- Search is opt-in for custom questions and library callers. Enable [DDGS](../web/README.md) with
  `--web-search` or pass `search=DDGSSearch()` from `src.web`. A custom provider
  implements `async search(query, limit)` and returns a sequence of `SearchHit`
  objects. The host commits sources and observations together. The final
  `RunResult.citations` resolves source IDs to the stored titles and URLs.
- To read search results, pass `documents=DocumentReader()` from `src.web`.
  [Document actions](../web/README.md#reading-documents) return citable passages
  and preserve page references in `RunResult.citations`. The host stores the
  full extracted text in SQLite for subsequent local searches.
- The [context manager](../context/README.md) handles memory recall, current
  workspace generation and compaction. Configure `context_policy` and
  `count_tokens` for your model. Reserve space for the schema and output.
- Use `on_event` for a short synchronous listener. Events are persisted before
  notification. Listener exceptions are logged without exposing their contents.
- Pass `checker(memory, answer)` to evaluate task-specific requirements. Return
  a correction string for another attempt or `None` to accept. The built-in
  review checks claim references, conflicting records, stated assumptions and
  required output labels. It cannot establish the mathematical truth of a
  free-form answer.

Put caveats about scope and generalization in `answer.limitations`. A worked
example can be complete even if it tells us little about a population.
An accepted answer is `completed` when every claim passed an automated check,
and `completed_unverified` otherwise. If a run ends after a rejected answer,
`RunResult.draft` and `draft_feedback` keep that answer and the corrections.
Review lists all corrections together.

Reserve `answer.unresolved` for requested results that are missing or lack
evidence. Those gaps yield a partial result and appear in `RunResult.unresolved`.

Use source or passage IDs for published claims and successful `execute_code`
observation IDs for calculations. If the same claim also lists a redundant
search, document or recall observation, the loop removes that reference
before review. Retrieval observations alone cannot support claims.

## Verification and replanning

The [claim verifier](../verif/README.md) runs during final review. Use
`verify_claim` for an earlier check, or `--strict-verification` to require
passing checks on all submitted claims. Check failures include a correction
or a counterexample when available.

Each controller message lists recent calculation, passage, supported and
conflicting IDs. It recommends investigation, review, synthesis, replanning
or finishing based on progress and remaining resources. Full source text
stays available through recall even when repeated excerpts are omitted from
memory updates.

Repeating the last successful complete cell in the current interpreter
requires `rerun=true`. A failed cell, changed interpreter or intervening cell
allows a fresh attempt. Immediate repeats of successful document requests
and checks return a reference to the existing result. Three identical
decision rejections stop the run by default. Invalid structured replies
report the failing field and validation category when available.

## Budgets and recovery

The first ready subtask starts automatically. Completing it links the successful
tool results obtained since it started, which counts as progress.

Use task IDs such as `T1` in `completed_subtasks`, prior knowledge IDs such as
`K1` in `depends_on`, and sources or observations in `evidence_ids`. The loop
also accepts an exact task description when it identifies a single task.
For a final answer, leave the memory update empty. If it references an unknown
task or knowledge entry, the loop logs `memory_update_skipped`, discards the
whole update and reviews the answer against committed evidence. Updates that
introduce assumptions require correction so review can account for them.

The defaults allow 30 iterations, 20 model requests including retries, 16 tool
calls, 16,000 generated tokens and 600 seconds. A request can lower the host
limits. Each call reserves up to 4,096 generated tokens before dispatch.
The controller sets aside up to `LoopPolicy.final_token_reserve` (3,000
by default, or a fifth of a smaller budget with a floor of 1,024) while enough
budget remains for another turn. Near the token limit, in the last
`LoopPolicy.finish_calls` requests (3 by default, fewer for small budgets) or
when tools are exhausted, it requests a final answer. The spare requests allow
corrections to a rejected answer. Missing usage retains the reservation and increments `usage.estimated_calls`.
Cost limits require host-supplied `LoopPolicy(pricing=Pricing(...))` with rates
in USD per million tokens. Cost estimates use a conservative input allowance
and omit provider-specific discounts. Refusals end the run immediately.

Rate limits, server errors and lost connections are retried up to
`max_transient_retries` times (5 by default) with exponential backoff. The loop
waits longer if the provider sends `Retry-After`. Invalid replies have a separate
limit, `max_retries`. Every retry counts as a model request. Use
`store.failures(run_id)` to read the raw text of rejected replies.

If the sandbox cannot start, the model receives an error observation and can
finish with other evidence. `RunResult.diagnostic` gives the cause.

Two equivalent failures prompt a different implementation. Three repeated
actions prompt a strategy change. A further repetition ends the investigation.
Five turns without progress request replanning in the next decision. A
calculation with new output pauses this count without resetting it. Ten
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
