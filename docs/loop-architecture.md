## 1. High-level architecture

```text
                     User Query
                         │
                         ▼
                    Initialize
                         │
                         ▼
              ┌─── Build Context ◄──────────────┐
              │          │                      │
              │          ▼                      │
              │      LLM Decision               │
              │          │                      │
              │          ▼                      │
              │    Validate Response            │
              │          │                      │
              │          ▼                      │
              │    Update Memory                │
              │          │                      │
              │          ▼                      │
              │     Dispatch Action             │
              │          │                      │
              │    ┌─────┼────────┬─────────┐   │
              │    ▼     ▼        ▼         ▼   │
              │  Code  Search   Verify    Finish│
              │    │     │        │         │   │
              │    └─────┼────────┘         │   │
              │          ▼                  ▼   │
              │     Observation          Review │
              │          │                  │   │
              │          ▼                  ├───┘
              │    Record Results           │
              │          │                  ▼
              │          ▼              Final Answer
              │    Evaluate Progress
              │          │
              │          ▼
              │    Compact Memory
              │      (if needed)
              │          │
              └──────────┘
```

The important thing here is that **one iteration normally requires only one LLM call**.

Planning, memory management, reflection, and action selection can happen within the same response.

## 2. Separate the loop into six components

| Component | Responsibility | Uses LLM |
|---|---|---|
| Controller | Lifecycle, iteration, termination | No |
| Context builder | Construct the next model input | No |
| Decision engine | Decide what to do next | Yes |
| Executor | Execute selected action | No |
| Memory manager | Validate and apply memory updates | No |
| Evaluator | Detect stagnation, failures, and completion | Mostly no |

This gives us independently testable components.

## 3. The agent state

I'd introduce an `AgentState` that contains everything required to resume an investigation.

```python
class AgentState(BaseModel):
    run_id: str

    status: RunStatus = RunStatus.PENDING
    iteration: int = 0

    memory: WorkingMemory
    budget: Budget
    metrics: Metrics

    last_observation: Observation | None = None
    final_answer: FinalAnswer | None = None

    consecutive_failures: int = 0
    iterations_without_progress: int = 0

    started_at: datetime
```

With explicit lifecycle states:

```python
class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"
```

I'd keep live objects such as the OpenAI client, sandbox session, and database connections outside `AgentState` so that the state remains serializable.

## 4. The decision schema

Every iteration, the model produces a structured decision containing three things:

- Relevant updates to its working memory.
- The immediate objective of its next action.
- The action to execute.

```python
class AgentDecision(BaseModel):
    memory_update: MemoryUpdate

    objective: str

    action: (
        ExecuteCode
        | WebSearch
        | Verify
        | FinalAnswer
    )
```

### Example decision

```json
{
  "memory_update": {
    "new_knowledge": [
      {
        "statement": "The polynomial has four linear factors",
        "evidence_ids": ["obs_3"]
      }
    ],
    "completed_subtasks": ["task_2"],
    "new_hypotheses": [],
    "new_subtasks": [],
    "failed_approaches": []
  },
  "objective": "Check candidate roots using exact arithmetic",
  "action": {
    "type": "execute_code",
    "code": "print([f(x) for x in [-2, -1, 1, 2]])"
  }
}
```

The `objective` field is useful for debugging, trajectory visualization, and progress evaluation. A short description of the intended operation is sufficient.

### Available actions

| Action | Purpose |
|---|---|
| `ExecuteCode` | Perform scientific and mathematical computations |
| `WebSearch` | Retrieve external information |
| `Verify` | Request a specific verification procedure |
| `FinalAnswer` | Propose a final answer |

I'd initially implement verification through code execution and deterministic checks. We can introduce a dedicated `Verify` action once the verification subsystem provides capabilities beyond ordinary code execution.

I wouldn't introduce separate `Think`, `Plan`, `Reflect`, or `Remember` actions initially. Those would consume additional iterations unnecessarily.

## 5. The actual loop

At its core, I'd want something approximately this simple.

```python
class AgentLoop:
    def __init__(
        self,
        model: Model,
        executor: Executor,
        context_builder: ContextBuilder,
        memory: MemoryManager,
        evaluator: Evaluator,
        store: StateStore,
    ):
        self.model = model
        self.executor = executor
        self.context_builder = context_builder
        self.memory = memory
        self.evaluator = evaluator
        self.store = store

    async def run(self, state: AgentState) -> RunResult:
        state.status = RunStatus.RUNNING

        try:
            while state.status == RunStatus.RUNNING:

                # 1. Check execution budget
                if state.budget.exhausted():
                    return self.partial_result(state)

                state.iteration += 1

                # 2. Construct context
                context = self.context_builder.build(state)

                # 3. Obtain a decision
                decision = await self.model.decide(context)

                # 4. Validate decision
                self.validate(decision, state)

                # 5. Apply memory updates
                self.memory.apply(
                    state.memory,
                    decision.memory_update,
                )

                # 6. Handle proposed completion
                if isinstance(decision.action, FinalAnswer):
                    review = self.evaluator.review(
                        state,
                        decision.action,
                    )

                    if review.accepted:
                        return self.complete(
                            state,
                            decision.action,
                        )

                    observation = review.observation

                else:
                    # 7. Execute action
                    observation = await self.executor.execute(
                        decision.action,
                        state,
                    )

                # 8. Record observation
                self.memory.record(
                    state.memory,
                    decision,
                    observation,
                )

                state.last_observation = observation

                # 9. Evaluate progress
                self.evaluator.update(state)

                # 10. Checkpoint
                await self.store.save(state)

        finally:
            await self.executor.close()
```

This is the conceptual control flow. The implementation would also need cancellation, model retries, transactional persistence, usage accounting, and error handling.

I'd aim to keep the main loop this readable even as the rest of the system grows.

## 6. Context construction

Each iteration, the context builder constructs a fresh view of working memory.

```text
┌──────────────────────────────────────────┐
│ System Instructions                      │
├──────────────────────────────────────────┤
│ Available Actions                        │
├──────────────────────────────────────────┤
│ Original User Objective                  │
├──────────────────────────────────────────┤
│ Current Plan                             │
├──────────────────────────────────────────┤
│ Established Knowledge                    │
├──────────────────────────────────────────┤
│ Active Hypotheses                        │
├──────────────────────────────────────────┤
│ Failed Approaches                        │
├──────────────────────────────────────────┤
│ Sandbox Inventory                        │
├──────────────────────────────────────────┤
│ Relevant Sources                         │
├──────────────────────────────────────────┤
│ Recent Actions and Observations          │
├──────────────────────────────────────────┤
│ Latest Observation                       │
├──────────────────────────────────────────┤
│ Remaining Budget                         │
└──────────────────────────────────────────┘
```

I'd rebuild this dynamically from state instead of indefinitely appending messages to a conversation.

```python
class ContextBuilder:
    def build(self, state: AgentState) -> Context:
        return Context(
            task=state.memory.task,
            plan=self.get_active_plan(state),
            knowledge=self.select_knowledge(state),
            failures=self.select_failures(state),
            workspace=self.get_workspace(state),
            sources=self.select_sources(state),
            trajectory=self.recent_steps(state),
            observation=state.last_observation,
            budget=state.budget.remaining(),
        )
```

This gives us fine-grained control over what the model sees at every iteration.

## 7. Action execution

I'd use a simple action registry.

```python
class Executor:
    def __init__(self, sandbox, web, verifier):
        self.handlers = {
            ExecuteCode: sandbox.execute,
            WebSearch: web.search,
            Verify: verifier.verify,
        }

    async def execute(self, action, state):
        handler = self.handlers[type(action)]
        return await handler(action, state)
```

Each action produces a normalized observation.

```python
class Observation(BaseModel):
    id: str
    action_id: str

    status: Literal[
        "success",
        "error",
        "timeout",
        "rejected"
    ]

    content: str

    artifact_ids: list[str]
    duration_ms: int

    truncated: bool = False
```

The agent receives execution errors as observations, allowing it to recover naturally.

For example:

```text
Iteration 4
  Action       ExecuteCode
  Observation  NameError: name 'matrix' is not defined

Iteration 5
  Action       ExecuteCode
  Code         from sage.all import matrix
  Observation  Success
```

An expected tool failure shouldn't crash the agent loop.

## 8. Progress evaluation — very important

One of the biggest problems with autonomous agent loops is that they can spend a lot of time doing things without making meaningful progress.

I'd introduce a lightweight evaluator that runs after every iteration.

### Signals to track

| Signal | Interpretation |
|---|---|
| New supported knowledge | Potential progress |
| Subtask completed with evidence | Progress |
| Hypothesis refuted | Useful research progress |
| Successful independent verification | Progress |
| Repeated identical action | Possible stagnation |
| Repeated identical error | Recovery failure |
| Repeated search queries | Possible stagnation |
| Several iterations with no new evidence | Possible stagnation |

A successful code execution alone shouldn't count as research progress.

### Recovery policy

I'd start with configurable thresholds like these:

| Condition | Controller response |
|---|---|
| Same error twice | Request a different implementation |
| Equivalent action repeated three times | Request a change in strategy |
| Five iterations without progress | Trigger reflection |
| Continued stagnation after reflection | Replan or return partial findings |
| Budget exhausted | Terminate with available findings |

These are initial heuristics that we'd tune through evaluations.

## 9. Reflection and replanning

For a research agent, I do think reflection is useful. However, I would make it **conditional**.

Running a separate reflection model call after every iteration approximately doubles the number of model calls.

Instead:

```text
Normal Loop
     │
     ▼
Progress Evaluator
     │
     ├── Progress detected ──────► Continue
     │
     ├── Recoverable error ──────► Retry differently
     │
     ├── Contradiction ──────────► Verify
     │
     ├── Stagnation ─────────────► Reflect / Replan
     │
     └── Budget exhausted ───────► Finish
```

When reflection is triggered, the controller can include an additional instruction in the next model request.

```text
The investigation has made no measurable progress
during the previous five iterations.

Review the failed approaches and active assumptions.
Identify an alternative strategy, update the plan,
and select the next action.
```

This can happen within the existing decision call.

Later, we could introduce a more capable model specifically for difficult replanning situations.

## 10. Termination conditions

I'd make termination a first-class component.

The agent should be able to finish for several reasons.

```python
class StopReason(StrEnum):
    OBJECTIVE_MET = "objective_met"
    MAX_ITERATIONS = "max_iterations"
    TOKEN_LIMIT = "token_limit"
    TIME_LIMIT = "time_limit"
    COST_LIMIT = "cost_limit"
    STAGNATION = "stagnation"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    USER_CANCELLED = "user_cancelled"
    FATAL_ERROR = "fatal_error"
```

### Budget

```python
class Budget(BaseModel):
    max_iterations: int = 30
    max_model_calls: int = 40
    max_output_tokens: int = 32000
    max_execution_seconds: int = 600
    max_tool_calls: int = 30
    max_cost_usd: float | None = None
```

Track actual usage separately.

### Completion review

When the model returns a final answer, the controller should check:

- Have the user's requested outputs been provided?
- Are referenced evidence IDs valid?
- Are there unresolved contradictions?
- Are required verification checks complete?
- Are unsupported conclusions appropriately qualified?
- Are mathematical assumptions explicitly stated where necessary?

Deterministic checks can cover the structural requirements. Semantic correctness may require additional evaluation or a specialized verifier.

The agent should also be allowed to conclude that a problem remains unsolved.

## 11. Event-driven architecture

One thing I'd incorporate from the beginning is an internal event system.

```python
class EventType(StrEnum):
    RUN_STARTED = "run_started"
    ITERATION_STARTED = "iteration_started"
    CONTEXT_BUILT = "context_built"
    MODEL_CALLED = "model_called"
    DECISION_RECEIVED = "decision_received"
    MEMORY_UPDATED = "memory_updated"
    ACTION_STARTED = "action_started"
    ACTION_COMPLETED = "action_completed"
    ACTION_FAILED = "action_failed"
    REFLECTION_TRIGGERED = "reflection_triggered"
    CHECKPOINT_SAVED = "checkpoint_saved"
    RUN_COMPLETED = "run_completed"
```

```text
                   Agent Loop
                       │
                       ▼
                  Event Stream
                       │
        ┌──────────┬───┴─────┬──────────┐
        ▼          ▼         ▼          ▼
      Logger     Storage   Metrics    UI / CLI
```

This makes it straightforward to add:

- Real-time execution streaming
- Token and cost tracking
- Trajectory visualization
- Debugging
- Evaluation
- Checkpoint recovery
- A web interface later

A simple Python event dispatcher and SQLite are sufficient initially. No message broker is necessary.

For reliable recovery, persist accepted actions before dispatch and commit their observations afterward.

## 12. Proposed project structure

```text
src/
├── agent.py
├── config.py
│
├── loop/
│   ├── __init__.py
│   ├── controller.py
│   ├── decision.py
│   ├── executor.py
│   ├── evaluator.py
│   ├── termination.py
│   ├── events.py
│   └── budget.py
│
├── memory/
│   ├── working.py
│   ├── context.py
│   ├── knowledge.py
│   ├── trajectory.py
│   ├── compact.py
│   └── store.py
│
├── types/
│   ├── state.py
│   ├── actions.py
│   ├── observations.py
│   ├── memory.py
│   └── events.py
│
├── llm/
│   ├── client.py
│   └── prompts.py
│
├── sandbox/
├── verif/
└── web/
```

## 13. Should we have an outer and inner loop?

Eventually, yes. I would start with a single loop and introduce hierarchy as the research tasks become more complex.

```text
             Research Loop
            (outer loop)
                  │
     ┌────────────┼────────────┐
     ▼            ▼            ▼
  Subtask A    Subtask B    Subtask C
     │            │            │
     ▼            ▼            ▼
  CodeAct      CodeAct      CodeAct
   Loop         Loop         Loop
     │            │            │
     └────────────┼────────────┘
                  ▼
          Integrate Results
                  │
                  ▼
          Verify Conclusions
```

| Outer loop | Inner loop |
|---|---|
| Research strategy | Code execution |
| Problem decomposition | Debugging |
| Hypothesis management | Calculations |
| Approach selection | Local verification |
| Global progress | Subtask progress |
| Final synthesis | Intermediate results |

Both could initially use the same LLM, controller implementation, and execution infrastructure, with different context and budgets.

---

## My recommendation for our MVP

I'd build a **single, asynchronous, stateful CodeAct loop** with these capabilities:

- One LLM call per normal iteration.
- Structured decisions using Pydantic.
- Memory updates alongside actions.
- Persistent sandbox execution.
- Dynamic context construction.
- Deterministic progress evaluation.
- Conditional reflection and replanning.
- Explicit termination policies.
- Append-only execution events.
- Checkpointing and recovery.

I'd also design three interfaces particularly carefully from day one.

```python
decision = await model.decide(context)

observation = await executor.execute(decision.action)

state = reducer.apply(state, event)
```

That last one is especially interesting. If we model the agent as a state machine where events describe every state transition, we can reconstruct investigations, inspect intermediate states, and eventually branch from earlier research checkpoints.

**That could become a very powerful capability for a mathematical research agent, particularly when exploring multiple solution strategies and backtracking from unsuccessful approaches.**