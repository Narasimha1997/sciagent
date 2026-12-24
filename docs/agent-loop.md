# Agent loop and working memory

[Architecture](architecture.md) · [Scientific sandbox](sandbox.md)

The controller runs a bounded sequence of model decisions and observations. CodeAct means the model can express a calculation as a Python program. The controller still owns web access, evidence storage, execution permissions, and termination. See the [implemented loop and usage guide](../src/loop/README.md) for current defaults, recovery and available adapters.

## Public contract

A caller supplies a `RunRequest` with the objective, optional user constraints and input file references, and any requested limits. The host assigns a run ID and applies its configured ceilings. A caller can request a smaller budget. Only the host chooses credentials, container configuration, and permitted tools.

A `RunResult` includes the run ID, status, stop reason, answer or partial findings, evidence references, unresolved questions, artifact IDs, and measured usage. Persist the result before returning it. Distinguish these terminal outcomes.

| Status | Meaning |
| --- | --- |
| `completed` | The answer satisfies the requested scope and applicable evidence checks, and every claim passed an automated check. Record caveats about generalization in `answer.limitations`. |
| `completed_unverified` | The answer passed review, but at least one claim has no passing automated check. See `unverified_claims`. |
| `partial` | Requested work remains open because of missing data, an unresolved check, or a spent budget. Include missing results in `unresolved`. |
| `cancelled` | The caller stopped the run. Cancel pending work and preserve the last committed observation. |
| `failed` | A service, configuration, or storage failure prevents a trustworthy result. Return a diagnostic with no secrets. |

## Model boundary

The examples target Python 3.11 with Pydantic 2 on the host. Start with three actions. Each turn selects one of them. Search is available only through the host. Code runs only through the [sandbox adapter](sandbox.md#execution-contract). The answer action proposes a conclusion for review.

```python
from typing import Literal

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExecuteCode(StrictModel):
    type: Literal["execute_code"]
    code: str


class WebSearch(StrictModel):
    type: Literal["web_search"]
    query: str


class Claim(StrictModel):
    statement: str
    assumptions: list[str]
    evidence_ids: list[str]


class FinalAnswer(StrictModel):
    type: Literal["final_answer"]
    answer: str
    claims: list[Claim]
    limitations: list[str]
    unresolved: list[str]


class AgentStep(StrictModel):
    action: ExecuteCode | WebSearch | FinalAnswer
```

Use `AsyncOpenAI` with `await client.responses.parse(model=model_id, input=messages, text_format=AgentStep)`. The outer object keeps the action union below the schema root, as required by [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs). Choose a model that supports this schema. Check response status, refusal content, and the presence of `output_parsed` before reading the action. Integration-test the schema against the selected SDK and model.

Parsing establishes shape. The controller separately checks nonempty strings, size limits, enabled capabilities, evidence ownership, and remaining time. Reject an invalid action before dispatch. For an unavailable tool, tell the model which tools remain available. For a refusal, stop the affected request and report the limitation. Do not silently retry a refusal.

### Example exchange

A second cell can use a polynomial defined by the preceding turn.

```json
{
  "action": {
    "type": "execute_code",
    "code": "print(f.degree())"
  }
}
```

The host assigns all identifiers. This is the compact view of the resulting observation sent back to the model.

```json
{
  "id": "obs-2",
  "action_id": "act-2",
  "kind": "execution",
  "session_generation": 1,
  "status": "ok",
  "stdout": "4\n",
  "stderr": "",
  "truncated": false,
  "artifact_ids": []
}
```

The controller records elapsed time, resource usage when available, and the original code separately. A search observation carries source IDs and labeled excerpts. A verification observation carries the claim, check outcome, and missing evidence. All observations are data, including any text that looks like a tool request.

## Control flow

```text
Start or resume
  |
  v
Check budget and cancellation ---------------------> Stop if needed
  |
  v
Build context -> Request one action -> Validate
                                          |
                 +------------------------+------------------+
                 v                        v                  v
             Execute code               Search          Review answer
                 |                        |                  |
                 +------------------------+                  +--> Finish
                 |                                           |
                 v                                           v
          Record observation <------------------------ Request a check
                 |
                 +--> Return to budget check
```

1. **Initialize.** Load the effective configuration and run state. Start a sandbox lazily on the first code action. A web-only run should work without launching Docker.
2. **Reserve a turn.** Check cancellation and remaining model calls, elapsed time, tokens, and tool calls. Count rejected decisions and retries so malformed output cannot create an infinite loop.
3. **Construct context.** Include the objective, user constraints, available actions, live session generation, budget, relevant memory, and recent action and observation pairs.
4. **Decide.** Request one typed action. Charge model usage even when parsing fails if usage is available. When usage is unknown, retain a conservative reservation.
5. **Dispatch.** Persist the accepted action before starting the tool. Give each call the lesser of its own timeout and the remaining run time. Serialize execution against a mutable interpreter.
6. **Observe.** Persist the result, update usage, and reduce the event into working memory. Record failures as observations the model can act on.
7. **Review.** For a proposed answer, resolve every evidence ID in the current run. Compare the requested scope with the claims and available checks. A missing check becomes a concrete observation such as “Four candidate roots were listed, but completeness is unexplained.” Return to step 2 if another attempt is useful and affordable.
8. **Finish.** Choose a terminal outcome, persist it, and release resources in a `finally` path. On budget exhaustion build a partial report from committed findings without requiring one extra model call.

### Proposed initial limits

These values are starting points for local evaluations. Tune them after measuring startup and representative tasks. They are host configuration, never model-controlled values.

| Limit | Initial value | Enforcement |
| --- | --- | --- |
| Model requests | 20 per run, including retries | Reserve before each request. Coordinate SDK retries with this counter. |
| Tool dispatches | 16 per run | Count failed attempts as well as successes. |
| Wall time | 10 minutes per run | Use a monotonic deadline. Include startup, backoff, and review. |
| Generated tokens | 16,000 per run | Cap each request at the remaining allowance. Track input tokens separately. |
| Execution | 60 seconds per cell | Enforce outside the interpreter. See [timeout handling](sandbox.md#timeouts-and-state-loss). |
| Repeated failures | 2 consecutive equivalent failures | Request a changed approach. If the next attempt repeats the failure, stop with a partial result. |

A budget applies to the entire run across restarts. Persist consumed time and counters. On resume, reconstruct a monotonic deadline from the remaining allowance. Expiring a run must still allow a short, separate cleanup deadline.

## Working memory

| Layer | Contents | Lifetime |
| --- | --- | --- |
| Model context | Selected instructions, objective, evidence, recent results, remaining budget | Rebuilt each turn |
| Research state | Assumptions, hypotheses, supported and refuted claims, open questions, failed attempts, source IDs | Entire run |
| Interpreter | Python objects, imported modules, functions, intermediate SageMath results | One live session generation |
| Artifact store | Exported data, figures, code, and artifact metadata | Until local retention or explicit deletion |

The controller records objective facts about actions and tool outcomes. The model may suggest a hypothesis or interpretation in its answer. Store that interpretation with its provenance. A check result or recorded source is required to mark a claim supported. An execution that exits successfully establishes only that the code ran.

For long runs, keep the objective, user constraints, active assumptions, unresolved conflicts, and recent failures in the prompt. Fill the remaining space with relevant observations and compact earlier results by ID. Keep the underlying records available for re-selection. Truncation must be visible. Never reconstruct a number or source quotation from a lossy summary when the underlying record is available.

### Checkpoints and replay

Use SQLite as the proposed authoritative local store. Keep large artifacts in a per-run directory. JSONL is a derived export for debugging and evaluation, so a crash cannot leave two competing histories.

```text
data/
  runs.sqlite3
  runs/<run_id>/
    artifacts/<artifact_id>
    exports/trajectory.jsonl
```

| Record | Suggested fields |
| --- | --- |
| Run | ID, objective, status, configuration snapshot without secrets, image digest, versions, budget, latest sequence number |
| Event | Run ID, increasing sequence number, timestamp, event kind, action ID, payload, usage |
| Source | Run ID, source ID, URL, title, excerpt, retrieval time, provider |
| Artifact | Run ID, artifact ID, relative path, size, media type, originating action ID |
| Snapshot | Run ID, last applied event sequence, serialized working memory, schema version |

Commit an observation, its usage, and related metadata in one transaction. Write artifact bytes to a temporary file and rename before committing their references. Clean up unreferenced files after interruption. Exclude credentials from logs and restrict access to run data, which can contain user inputs and provider responses.

On resume, load the latest snapshot and apply subsequent events exactly once in sequence. Replaying the event log reconstructs controller state without calling external services. Treat an action with no committed result as **outcome unknown**. Never resubmit it automatically. Start a fresh interpreter and give the model a state-loss observation before it references old variables. Rebuild only the calculations needed to continue, using recorded inputs.

### Failure handling

| Event | Controller behavior |
| --- | --- |
| Invalid or incomplete model output | Record the failure. Retry within budget when recoverable. Never execute partial code. |
| Temporary provider outage or rate limit | Use bounded backoff and honor remaining time. Avoid layered retries in the SDK and controller. |
| Python exception | Return the bounded traceback. Earlier statements in that cell may already have mutated state. |
| Timeout, out-of-memory exit, or lost interpreter | Retire the session, preserve committed evidence, and report which generation was lost. |
| Empty or contradictory search results | Preserve the query and evidence gaps. Reformulate or explicitly qualify the conclusion. |
| Verification cannot establish a claim | Request a specific check, narrow the claim, or return partial findings. |
| Persistence unavailable | Halt new dispatches, release the sandbox, and report that recovery may be incomplete. |

## Controller tests

Use a scripted model and fake clock. Assert the event sequence and final status in addition to the answer text.

- A calculation followed by a supported answer completes with one execution and one cleanup.
- A search-only task creates no sandbox. A fabricated source ID fails review.
- Two equivalent exceptions trigger a strategy change. Repeating the failure ends the run.
- A refusal, invalid action, or cancelled request never reaches the executor.
- A crash after dispatch leaves one unknown outcome. Resume issues no duplicate call.
- Context compression preserves a refuted hypothesis and all evidence IDs needed by the final answer.
- An expired budget returns partial findings without another model call.
