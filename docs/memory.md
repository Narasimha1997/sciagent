## 1. Memory components

| Component | Purpose | Updated by |
|---|---|---|
| **Task memory** | Objective, constraints, success criteria | Controller |
| **Plan memory** | Subproblems, dependencies, current focus | Agent |
| **Knowledge memory** | Facts, hypotheses, assumptions, discoveries | Agent + verifier |
| **Trajectory memory** | Actions, observations, execution history | Controller |
| **Failure memory** | Failed approaches and their causes | Agent + controller |
| **Workspace memory** | Variables, functions, files, intermediate results | Sandbox + controller |
| **Source memory** | References, citations, retrieved research | Web tool + agent |

These can all live inside a single `WorkingMemory` object initially.

## 2. Task memory

This is the anchor of the entire investigation. It should survive every context compression cycle.

```python
class Task(BaseModel):
    objective: str
    constraints: list[str]
    success_criteria: list[str]
    required_outputs: list[str]
```

Example:

```json
{
  "objective": "Find all real roots of x^4 - 5x^2 + 4",
  "constraints": [
    "Use exact arithmetic"
  ],
  "success_criteria": [
    "Identify every real root",
    "Demonstrate completeness"
  ],
  "required_outputs": [
    "Roots",
    "Mathematical justification"
  ]
}
```

I'd keep the original user objective immutable. The agent can refine its interpretation separately.

## 3. Plan memory

Research is rarely linear. The agent needs to break problems down, change strategies, and revisit previous decisions.

```python
class SubTask(BaseModel):
    id: str
    description: str
    status: Literal[
        "pending",
        "in_progress",
        "completed",
        "blocked",
        "abandoned"
    ]
    dependencies: list[str]
    result_ids: list[str]
```

Example:

```text
Objective
├── [✓] Establish polynomial domain
├── [✓] Factor polynomial
├── [✓] Find candidate roots
├── [→] Verify candidate roots
└── [ ] Establish completeness
```

I'd start with a flat list of subtasks with dependency IDs. You can represent a dependency graph without introducing a graph database or specialized planning framework.

Also, planning should be optional for simple questions.

## 4. Knowledge memory

**This is probably the most important component for a scientific agent.**

The agent needs to distinguish between what it knows, what it suspects, and what it has disproved.

```python
class KnowledgeEntry(BaseModel):
    id: str
    statement: str

    kind: Literal[
        "assumption",
        "hypothesis",
        "definition",
        "observation",
        "conclusion"
    ]

    status: Literal[
        "unverified",
        "supported",
        "refuted",
        "disputed"
    ]

    evidence_ids: list[str]
    depends_on: list[str]
    created_at_step: int
```

Example:

| ID | Statement | Kind | Status |
|---|---|---|---|
| K1 | The polynomial has degree four | Observation | Supported |
| K2 | All roots are integers | Hypothesis | Supported |
| K3 | The polynomial has repeated roots | Hypothesis | Refuted |
| K4 | The roots are −2, −1, 1, 2 | Conclusion | Supported |

### Knowledge dependencies

I'd explicitly track relationships between knowledge entries.

```text
K1 ──────────────┐
                 ├──► K4
K5 ──────────────┘
```

If an assumption is later refuted, dependent conclusions can be flagged for re-evaluation.

This becomes particularly useful for long mathematical derivations where an incorrect intermediate result can invalidate several subsequent computations.

### Verification records

Keep verification separate from the knowledge entry itself.

```python
class Verification(BaseModel):
    knowledge_id: str

    method: Literal[
        "numerical",
        "symbolic",
        "logical",
        "source",
        "formal"
    ]

    outcome: Literal[
        "passed",
        "failed",
        "inconclusive"
    ]

    evidence_ids: list[str]
    details: str
```

A hypothesis could have multiple numerical checks, one symbolic check, and eventually a formal proof.

This also makes future Lean integration straightforward.

## 5. Trajectory memory

This is the complete execution history of the agent.

```python
class TrajectoryStep(BaseModel):
    step_id: int
    action: AgentStep
    observation_id: str
    timestamp: datetime
    duration_ms: int
    input_tokens: int
    output_tokens: int
```

I'd make this **append-only**.

The agent should never be able to rewrite its execution history. This is useful for:

- Debugging
- Reproducibility
- Checkpointing
- Agent evaluation
- Understanding failed research trajectories
- Reconstructing previous computations

However, only a small portion of this history needs to be included in every LLM request.

## 6. Failure memory

I'd give failed approaches their own representation instead of relying on the agent to rediscover them from its trajectory.

```python
class FailedApproach(BaseModel):
    id: str
    approach: str
    reason: str

    category: Literal[
        "mathematical",
        "implementation",
        "resource_limit",
        "invalid_assumption",
        "inconclusive"
    ]

    related_step_ids: list[int]
    retry_conditions: list[str]
```

Example:

```json
{
  "id": "F1",
  "approach": "Direct symbolic integration",
  "reason": "Computation exceeded the execution timeout",
  "category": "resource_limit",
  "related_step_ids": [8, 9],
  "retry_conditions": [
    "Simplify the expression first",
    "Use a different substitution"
  ]
}
```

The distinction between failure categories matters.

A computation timing out doesn't mean the mathematical approach is incorrect. Similarly, a syntax error doesn't invalidate a hypothesis.

This memory should help the agent avoid unproductive repetition while allowing justified retries.

## 7. Workspace memory

Since we're using a persistent sandbox, we already have a form of external working memory.

The agent needs an awareness of what currently exists inside it.

```python
class WorkspaceItem(BaseModel):
    name: str

    kind: Literal[
        "variable",
        "function",
        "module",
        "file",
        "plot",
        "dataset"
    ]

    description: str
    created_at_step: int
    session_generation: int
    available: bool
```

Example:

```text
Active sandbox — Generation 1

Variables
  A       SageMath matrix, 100 × 100
  eig     Computed eigenvalues of A
  f       Polynomial over QQ

Functions
  calculate_residual(A, x)
  verify_solution(x)

Files
  /workspace/results.csv
  /workspace/eigenvalues.png
```

You don't want to inject a 100 × 100 matrix into the LLM context every iteration.

Instead, let the agent know that `A` exists and allow it to inspect the object through code when necessary.

If the interpreter resets, invalidate the previous generation's live workspace entries automatically.

## 8. Source memory

For research tasks, every externally retrieved claim should be traceable.

```python
class Source(BaseModel):
    id: str
    title: str
    url: str
    retrieved_at: datetime
    excerpts: list[str]
    related_knowledge_ids: list[str]
```

Later, this could support:

- DOI
- Publication date
- Authors
- PDF references
- Page numbers
- Equation numbers
- Dataset versions

This will help the agent generate citations without reconstructing URLs from memory.

---

# Putting everything together

I'd structure the overall working memory something like this.

```python
class WorkingMemory(BaseModel):
    run_id: str

    task: Task

    plan: list[SubTask] = Field(default_factory=list)

    knowledge: dict[str, KnowledgeEntry] = Field(
        default_factory=dict
    )

    verifications: list[Verification] = Field(
        default_factory=list
    )

    failures: list[FailedApproach] = Field(
        default_factory=list
    )

    workspace: dict[str, WorkspaceItem] = Field(
        default_factory=dict
    )

    sources: dict[str, Source] = Field(
        default_factory=dict
    )

    trajectory: list[TrajectoryStep] = Field(
        default_factory=list
    )
```

For longer runs, trajectory entries and large observations can be loaded from SQLite on demand.

## 9. How does memory interact with the LLM?

This is another important architectural decision.

**Working memory and LLM context should be separate components.**

```text
                    Working Memory
                          │
          ┌───────────────┼───────────────┐
          │               │               │
       Knowledge       Trajectory      Workspace
          │               │               │
          └───────────────┼───────────────┘
                          │
                          ▼
                   Context Builder
                          │
                 Select relevant items
                 Compress old results
                 Apply token budget
                          │
                          ▼
                     LLM Context
                          │
                          ▼
                         LLM
                          │
                          ▼
                 Action + Memory Updates
```

The working memory can grow throughout the investigation. The context builder decides what the model needs for the next decision.

### Proposed context allocation

For example, with a 32k-token input budget:

| Component | Allocation |
|---|---:|
| System instructions and tool definitions | 3,000 |
| Original task | 1,000 |
| Current plan | 2,000 |
| Relevant knowledge | 6,000 |
| Recent trajectory | 10,000 |
| Failed approaches | 2,000 |
| Workspace inventory | 2,000 |
| Relevant sources | 4,000 |
| Reserve | 2,000 |
| **Total** | **32,000** |

These would be dynamic allocations. Unused capacity can be redistributed.

Initially, I'd use deterministic selection based on:

- Recency
- Current subtask
- Knowledge dependencies
- Unresolved hypotheses
- Relevant failures
- Explicit references
- Token budget

No embeddings or vector database required.

## 10. How should the agent update memory?

There are three approaches.

| Approach | Advantages | Disadvantages |
|---|---|---|
| Dedicated memory tools | Explicit operations, easy to audit | Additional agent steps |
| Structured updates alongside actions | No additional model call, low overhead | More complex response schema |
| Separate memory management agent | Independent consolidation | Additional cost and latency |

**I'd choose structured updates alongside actions.**

Extend our existing `AgentStep` schema.

```python
class MemoryUpdate(BaseModel):
    new_knowledge: list[KnowledgeDraft]
    new_hypotheses: list[str]
    completed_subtasks: list[str]
    new_subtasks: list[str]
    failed_approaches: list[FailureDraft]


class AgentStep(BaseModel):
    memory_update: MemoryUpdate

    action: ExecuteCode | WebSearch | FinalAnswer
```

The model can return something like:

```json
{
  "memory_update": {
    "new_knowledge": [
      {
        "statement": "The polynomial has four linear factors",
        "evidence_ids": ["obs-3"]
      }
    ],
    "new_hypotheses": [],
    "completed_subtasks": ["T2"],
    "new_subtasks": [],
    "failed_approaches": []
  },
  "action": {
    "type": "execute_code",
    "code": "print(f.roots())"
  }
}
```

The memory updates refer to previously observed results. The controller validates and applies them before executing the next action.

### Memory ownership

| Operation | Agent | Controller |
|---|:---:|:---:|
| Propose hypothesis | ✓ | |
| Propose knowledge | ✓ | |
| Update plan | ✓ | |
| Record failed strategy | ✓ | ✓ |
| Assign IDs | | ✓ |
| Record tool outputs | | ✓ |
| Track token consumption | | ✓ |
| Validate evidence references | | ✓ |
| Set verification outcomes | | ✓ |
| Invalidate sandbox variables | | ✓ |
| Modify original objective | | |

This prevents the agent from declaring its own conclusions verified without supporting evidence.

## 11. Proposed directory structure

Given your existing project layout:

```text
src/
├── memory/
│   ├── __init__.py
│   ├── working.py
│   ├── knowledge.py
│   ├── trajectory.py
│   ├── workspace.py
│   ├── context.py
│   ├── compact.py
│   └── store.py
│
├── types/
│   ├── memory.py
│   ├── actions.py
│   └── observations.py
│
├── loop/
├── sandbox/
├── verif/
└── web/
```

| File | Responsibility |
|---|---|
| `working.py` | Main working memory interface |
| `knowledge.py` | Knowledge relationships and invalidation |
| `trajectory.py` | Append-only execution history |
| `workspace.py` | Sandbox inventory and lifecycle |
| `context.py` | Context selection and construction |
| `compact.py` | Compression and summarization |
| `store.py` | SQLite persistence and recovery |

## 12. What I'd actually implement first

I'd avoid building all seven components as independent subsystems immediately.

### Phase 1 — Essential

- Task memory
- Plan memory
- Knowledge entries with evidence references
- Recent trajectory
- Workspace inventory
- Structured memory updates
- Token-aware context builder
- SQLite persistence

### Phase 2 — Research capabilities

- Knowledge dependency tracking
- Contradiction detection
- Failure-aware retrieval
- Context compaction
- Verification records
- Checkpoint restoration

### Phase 3 — Long-term intelligence

- Shared semantic memory
- Cross-session knowledge retrieval
- Reusable mathematical techniques
- Research paper indexing
- Long-term procedural memory

---

One design principle I'd establish from the beginning is that the agent has **three distinct kinds of state**.

```text
Research State      What do I know?
Execution State     What have I computed?
Control State       What should happen next?
```

Working memory manages research state, the sandbox manages execution state, and the agent loop manages control state.

Keeping these boundaries clear will make the system considerably easier to extend when you introduce formal verification, long-running research tasks, and shared semantic memory.