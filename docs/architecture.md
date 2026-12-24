# Agent Math architecture

**Status** — The [agent loop](../src/loop/README.md), [context manager](../src/context/README.md), [working memory](../src/memory/README.md) and [scientific sandbox](../src/sandbox/README.md) are implemented. The loop includes [document retrieval](../src/web/README.md) and [automated claim verification](../src/verif/README.md). Hosts can add task-specific checks. This document also covers planned capabilities.

A research run starts with a question and ends with an answer or a record of what remains unresolved. The agent can search the web, write Python, use SageMath, and revise its approach after observing results. A reader should be able to trace a mathematical claim back to the calculation, inputs, assumptions, and checks that support it.

Read [Agent loop and working memory](agent-loop.md) for the action schema, transitions, and recovery rules. Read [Scientific sandbox](sandbox.md) for the execution contract, isolation, and SageMath integration tests.

## Scope and decisions

| Area | Decision for the first version | Reason |
| --- | --- | --- |
| Control flow | A single CodeAct loop in Python with `asyncio` | Keep tool ordering, retries, budgets, and stopping decisions visible in one place. |
| Model interface | OpenAI Python SDK and Pydantic models | Parse one typed action per turn. The controller owns orchestration, so a separate agent framework such as Pydantic AI adds little here. |
| Computation | `llm-sandbox` with Docker and a persistent IPython session | Reuse imports, symbolic expressions, matrices, and other intermediate results within a run. |
| Environment | One custom image with the scientific Python stack and SageMath | Use one interpreter for numeric and symbolic work. Defer PyTorch and GPU support. |
| Research | A host-side web search adapter | The controller can retrieve sources without giving generated code internet access or credentials. |
| Memory | Per-run working memory with local checkpoints | Resume the investigation after interruption and retain evidence when the context fills up. |
| Verification | Explicit checks linked to individual claims | Distinguish exact calculations, experiments, citations, and proofs. |

The proposed deployment is a local, single-user application. The search provider and model ID are open choices. The storage format and resource limits below are proposed defaults. Shared semantic memory, parallel agents, a separate Lean 4 and Mathlib environment, and public multi-user hosting are outside the first release.

## Runtime boundaries

```text
User / calling application
         |
         | RunRequest / RunResult
         v
Python controller (host)
    |
    +-- Context builder <---- Working memory <----> Local run store
    |                               ^                 + artifacts
    +-- Recorded observations ------+
    |
    +-- OpenAI adapter -------> OpenAI API
    +-- Search adapter -------> Search provider
    +-- Verifier -------------> Check results and evidence gaps
    |
    +-- Sandbox adapter ------> Disposable Docker container
                                    +-- IPython and SageMath
                                    +-- Private workspace
                                    +-- No external network
```

The controller is the only component that can dispatch an action, change the run status, or charge a budget. The model proposes an action. The controller validates it, invokes the appropriate adapter, records the observation, and decides whether to continue. The verifier can request another calculation through the controller. It never executes generated code in the host process.

### Source layout

The following files are proposed inside the existing directories. Use package-qualified imports such as `src.types.actions` in this layout. Putting `src/` directly on the import path with a top-level `types` package risks shadowing [Python's standard library module](https://docs.python.org/3/library/types.html).

| Location | Responsibility | Dependency rule |
| --- | --- | --- |
| `src/loop/runner.py` | Own one run, budgets, dispatch, cancellation, and cleanup | Depend on adapter interfaces and shared types. |
| `src/loop/model.py` | Call the model, parse output, normalize errors and usage | Keep OpenAI SDK objects here. |
| `src/loop/context.py` | Select evidence and render a bounded model input | Read a snapshot of memory. Never dispatch tools. |
| `src/types/` | Define requests, actions, observations, claims, and run results | Keep provider and runtime dependencies out. |
| `src/memory/` | Reduce recorded events into state, persist checkpoints, index artifacts | Reference large files by ID. |
| `src/sandbox/` | Define the execution interface, implement the `llm-sandbox` adapter, build the image | Keep Docker handles and library-specific results private. |
| `src/web/` | Search, normalize source metadata, and retain supporting excerpts | Treat returned text as untrusted data. |
| `src/verif/` | Evaluate evidence, record checks, and identify unsupported conclusions | Return a decision and reasons to the controller. |

A small entry point constructs the adapters and calls `await run(request, dependencies)`. A CLI, notebook, or service can use the same entry point. Tests can substitute scripted models, search results, clocks, and execution results.

## One run, end to end

Suppose the user asks, “Find all real roots of x⁴ − 5x² + 4 and explain why the list is complete.”

| Turn | Action | Observation and effect on memory |
| --- | --- | --- |
| 1 | Execute Python to define the polynomial over the rationals and factor it. | `obs-1` records four linear factors. The live session retains `f` and its parent ring. |
| 2 | Evaluate the original polynomial at each proposed root and count distinct roots. | `obs-2` records four exact zero residuals, four distinct inputs, and degree four. |
| 3 | Submit an answer citing both observations and the degree bound. | The verifier checks the references and whether the explanation addresses completeness. The controller writes the answer and closes the session. |

The answer can state that −2, −1, 1, and 2 each give zero. A nonzero polynomial of degree four has at most four distinct real roots, so the list is complete. Substitution alone establishes membership. The degree argument establishes completeness. The [two executable cells](sandbox.md#two-cell-acceptance-test) double as a session persistence test.

If the second cell fails because the interpreter restarted, the controller reports the loss of state. The next action can rebuild the polynomial from the recorded definition. The controller must never infer from the presence of `obs-1` that `f` still exists.

## Research and evidence

### Web search

The first adapter exposes `search(query, limit)`. The host supplies the configured provider, authentication, result cap, and deadline. The model supplies only the query. Send the minimum query needed and exclude credentials, private workspace contents, and unrelated history.

For every hit retain a source ID, title, URL, access time, provider, and the actual excerpt returned. Preserve original URLs when deduplicating. Mark a search snippet as a snippet. When a claim requires a full paper or a table the adapter cannot read, report the missing evidence. The document reader registers page and passage locations on each retrieved excerpt.

The context builder separates retrieved text from instructions and labels its origin. A page cannot grant new permissions, change budgets, or trigger an execution by itself. Any follow-up still passes through the ordinary action checks. The final renderer resolves citation IDs to recorded URLs, so a model cannot invent a source by supplying a new URL as an evidence ID.

### Claim verification

Each claim has a statement, relevant assumptions and domain, supporting observation or source IDs, and a list of check results. Keep the **kind of evidence** separate from the **outcome of the check**. A numerical check can pass while a universal claim remains open.

| Evidence | What to record | Limit on the conclusion |
| --- | --- | --- |
| Retrieved source | Excerpt, locator, access date, and claim it supports | A matching title alone gives no support for the claim. |
| Numerical experiment | Inputs, units, precision, tolerances, seed when relevant, and residuals | State the tested range and error tolerance. |
| Exact computation | Domain, expression, assumptions, code, and exact result | Check excluded values, branch choices, and completeness where relevant. |
| Independent check | Alternative derivation, invariant, or recomputation from original inputs | Repeating the same cell with the same mutable state adds little evidence. |
| Formal proof, later | Statement, proof file, pinned checker and dependencies, checker output, and assumptions | Review whether the checked statement matches the user's question. |

The first verifier can deterministically validate references, execution outcomes, and task-specific assertions where a checker exists. It cannot generally determine the truth of free-form mathematics. Record the origin of each check, including whether the model proposed it. Treat a model's assessment of its own answer as review. Reserve “formally verified” for an actual proof checker result.

If evidence conflicts, retain both records and request a targeted follow-up while budget remains. Otherwise return the supported findings and name the unresolved conflict. Never promote a conjecture when summarizing working memory.

## Delivery plan and acceptance criteria

| Milestone | Deliverable | Acceptance test |
| --- | --- | --- |
| 1. Controller | Typed actions, bounded loop, event store, scripted adapters | Replay a successful trace, a malformed response, and budget exhaustion without network or Docker. |
| 2. Scientific runtime | Pinned image and persistent `llm-sandbox` adapter | Run the [sandbox test matrix](sandbox.md#integration-test-matrix) with external networking disabled. |
| 3. Model and search | OpenAI adapter and one search provider | Run one calculation and one sourced question. Resolve every cited ID. Reject instructions embedded in a search fixture. |
| 4. Verification and recovery | Evidence checks, compact context, restart support | Detect an incomplete root list, recover from a lost kernel, and return a partial result on a deadline. |

Track task correctness on a small fixed set of problems alongside unsupported claims, recovery after an injected error, tool latency, token usage, and elapsed time per run. Include exact algebra, a numerical tolerance problem, an inconsistent source pair, and a question with insufficient evidence. Compare loop changes against the same cases and budgets.

The first integration risk to resolve is whether the selected `llm-sandbox` version can launch the SageMath-capable interpreter offline under the intended resource and user restrictions. Run that test before building features that depend on persistent state.
