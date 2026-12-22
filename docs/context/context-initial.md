The interesting challenge is that the context builder doesn't yet know what the agent will decide next. We can use the current subtask, previous action, latest observation, active hypotheses, and research dependencies to estimate what's relevant.

For our MVP, I'd make this entirely deterministic, without embeddings or additional LLM calls.

# 1. High-level architecture

```text
                    Agent State
                         │
                         ▼
                  Context Builder
                         │
                Construct Retrieval
                      Query
                         │
                         ▼
              ┌─────────────────────┐
              │   Working Memory    │
              │                     │
              │   Task              │
              │   Plan              │
              │   Knowledge         │
              │   Trajectory        │
              │   Failures          │
              │   Workspace         │
              │   Sources           │
              └──────────┬──────────┘
                         │
                         ▼
                 Candidate Selection
                         │
                         ▼
                 Dependency Expansion
                         │
                         ▼
                  Relevance Ranking
                         │
                         ▼
                  Token Budgeting
                         │
                         ▼
                  Context Assembly
                         │
                         ▼
                        LLM
```

I'd implement this as a pipeline of independent stages.

| Stage | Responsibility |
|---|---|
| Query construction | Determine the current research focus |
| Candidate selection | Retrieve potentially useful memory entries |
| Dependency expansion | Include prerequisites and supporting evidence |
| Ranking | Estimate the usefulness of each entry |
| Deduplication | Remove redundant information |
| Budgeting | Fit relevant information within token limits |
| Assembly | Construct the final model input |

# 2. Constructing the retrieval query

The original user query alone is insufficient for selecting context.

Consider a research task:

> Investigate the convergence of a numerical method and derive its error bounds.

At different iterations, the agent might be:

- Deriving the recurrence relation.
- Computing eigenvalues.
- Running numerical experiments.
- Investigating a failed convergence condition.
- Verifying the mathematical proof.

Each requires different context.

I'd construct an internal `ContextQuery` object.

```python
class ContextQuery(BaseModel):
    objective: str

    current_subtask_id: str | None
    current_subtask: str | None

    last_action: str | None
    last_observation: str | None

    active_hypothesis_ids: list[str]
    referenced_knowledge_ids: list[str]
    referenced_variables: list[str]

    recent_step_ids: list[int]

    phase: ResearchPhase
    remaining_budget: int
```

For example:

```json
{
  "objective": "Investigate convergence of the numerical method",
  "current_subtask_id": "T4",
  "current_subtask": "Determine spectral radius of iteration matrix",
  "last_action": "execute_code",
  "last_observation": "Computed eigenvalues [0.4, 0.7, 0.9]",
  "active_hypothesis_ids": ["H2"],
  "referenced_knowledge_ids": ["K3", "K7"],
  "referenced_variables": ["A", "eigenvalues"],
  "recent_step_ids": [12, 13, 14],
  "phase": "verification",
  "remaining_budget": 24000
}
```

The controller can construct this from structured state without asking another LLM to generate a retrieval query.

---

# 3. Classify memory by retrieval priority

I'd divide context into four categories.

## A. Persistent context — always included

Information that the agent should never lose.

- System instructions.
- Original user objective.
- User constraints.
- Success criteria.
- Available actions.
- Current research focus.
- Remaining budget.
- Latest observation.
- Critical unresolved contradictions.

## B. Active context — currently relevant

Information directly associated with the current subtask.

- Active hypotheses.
- Relevant mathematical definitions.
- Required assumptions.
- Relevant intermediate results.
- Subtask dependencies.
- Relevant workspace variables.

## C. Recent context — short-term continuity

- Previous 3–5 actions.
- Recent execution results.
- Recent errors.
- Recent discoveries.
- Recent strategy changes.

## D. Retrieved context — selectively recalled

- Older computations.
- Previous failed approaches.
- Research references.
- Completed subtasks.
- Historical experiments.
- Relevant code snippets.

```text
┌─────────────────────────────────────┐
│ Persistent Context                  │  Always
├─────────────────────────────────────┤
│ Active Context                      │  High priority
├─────────────────────────────────────┤
│ Recent Context                      │  Recency based
├─────────────────────────────────────┤
│ Retrieved Context                   │  Relevance based
└─────────────────────────────────────┘
```

This ensures that an old but mathematically essential assumption isn't discarded simply because it was established many iterations ago.

# 4. Memory needs retrieval metadata

To make this work effectively, I'd slightly extend our working memory design.

Every retrievable memory entry should carry some common metadata.

```python
class MemoryMetadata(BaseModel):
    id: str

    created_at_step: int
    updated_at_step: int
    last_accessed_step: int

    subtask_ids: list[str]
    related_ids: list[str]
    depends_on: list[str]

    tags: list[str]
    entities: list[str]

    importance: float

    token_count: int
```

Example:

```json
{
  "id": "K7",
  "created_at_step": 5,
  "updated_at_step": 8,
  "last_accessed_step": 12,
  "subtask_ids": ["T2", "T4"],
  "related_ids": ["H2"],
  "depends_on": ["K1", "K3"],
  "tags": ["convergence", "linear-algebra"],
  "entities": ["A", "spectral_radius"],
  "importance": 0.9,
  "token_count": 84
}
```

Some metadata can be assigned automatically by the controller.

| Metadata | Assigned by |
|---|---|
| Creation step | Controller |
| Update step | Controller |
| Token count | Context builder |
| Current subtask | Controller |
| Variable references | Sandbox inspector / code analysis |
| Tags | Agent or deterministic extraction |
| Knowledge dependencies | Agent, validated by controller |
| Importance | Controller heuristics and agent suggestions |

This gives us useful retrieval capabilities even without semantic search.

# 5. Dependency-based retrieval

I think this is particularly important for our mathematical agent.

Mathematical knowledge naturally forms a dependency graph.

Consider the following investigation:

```text
K1: Definition of matrix A
              │
              ▼
K2: Characteristic polynomial
              │
              ▼
K3: Eigenvalues of A
              │
              ▼
K4: Spectral radius of A
              │
              ▼
K5: Convergence conclusion
```

If the current subtask is verifying `K5`, the context builder needs to retrieve its prerequisites.

```python
def get_dependencies(
    knowledge_id: str,
    memory: WorkingMemory,
    max_depth: int = 3,
) -> set[str]:

    visited = set()

    def visit(entry_id: str, depth: int):
        if depth > max_depth:
            return

        if entry_id in visited:
            return

        visited.add(entry_id)

        entry = memory.knowledge.get(entry_id)

        if entry is None:
            return

        for dependency in entry.depends_on:
            visit(dependency, depth + 1)

    visit(knowledge_id, 0)

    return visited
```

Dependencies can receive higher retrieval priority than unrelated recent information. Critical assumptions should remain available even when they fall outside the ordinary traversal depth.

This also works for:

- Mathematical definitions.
- Proof lemmas.
- Intermediate calculations.
- Experimental assumptions.
- Derived formulas.
- Research citations.

We can implement this using ordinary dictionaries and adjacency lists.

# 6. Relevance scoring

Once we have candidate entries, we need a ranking mechanism.

I'd start with a weighted scoring function.

| Signal | Initial weight |
|---|---:|
| Current subtask relevance | 30% |
| Dependency relevance | 25% |
| Entity overlap | 15% |
| Recency | 10% |
| Importance | 10% |
| Lexical similarity | 10% |

Conceptually:

```python
def score(
    entry: MemoryEntry,
    query: ContextQuery,
) -> float:

    return (
        0.30 * subtask_relevance(entry, query)
        + 0.25 * dependency_relevance(entry, query)
        + 0.15 * entity_overlap(entry, query)
        + 0.10 * recency(entry, query)
        + 0.10 * entry.importance
        + 0.10 * lexical_similarity(entry, query)
    )
```

Each individual signal is normalized between 0 and 1.

These weights are starting heuristics. We'd adjust them based on actual agent trajectories.

### Recency

I'd use exponential decay.

\[
R(i)=e^{-\lambda(t-t_i)}
\]

Where:

- \(t\) is the current iteration.
- \(t_i\) is the iteration when the entry was updated.
- \(\lambda\) controls how quickly relevance decays.

```python
import math


def recency(
    current_step: int,
    updated_step: int,
    half_life: float = 10,
) -> float:

    age = max(0, current_step - updated_step)

    return math.exp(
        -math.log(2) * age / half_life
    )
```

| Age | Recency score |
|---|---:|
| 0 iterations | 1.00 |
| 5 iterations | 0.71 |
| 10 iterations | 0.50 |
| 20 iterations | 0.25 |
| 30 iterations | 0.125 |

Recency should have a relatively small weight for scientific problems. A definition established 50 iterations ago may still be fundamental to the current computation.

### Entity overlap

Suppose the current investigation references:

```python
{"A", "eigenvalues", "spectral_radius"}
```

An older memory entry references:

```python
{"A", "eigenvalues", "characteristic_polynomial"}
```

We could use Jaccard similarity.

```python
def entity_overlap(
    first: set[str],
    second: set[str],
) -> float:

    union = first | second

    if not union:
        return 0.0

    return len(first & second) / len(union)
```

For code-related memory, Python's `ast` module could help extract referenced identifiers automatically.

For lexical similarity, simple keyword matching or BM25 should be sufficient initially.

---

# 7. Token budgeting

This is where I'd spend a reasonable amount of engineering effort.

We shouldn't select context based purely on the number of entries.

Consider two memory entries:

| Entry | Relevance | Tokens |
|---|---:|---:|
| Mathematical definition | 0.92 | 60 |
| Numerical experiment output | 0.95 | 8,000 |

The experiment might only require a 100-token summary to answer the current question.

I'd give each memory entry multiple representations.

```python
class MemoryRepresentation(BaseModel):
    full: str
    summary: str
    compact: str
```

Example:

| Representation | Content |
|---|---|
| Full | Code, matrix, eigenvalues, complete execution output |
| Summary | Matrix dimensions, method, eigenvalues, relevant assumptions |
| Compact | `K7: Spectral radius of A = 0.9 [obs_14]` |

The context builder can choose the representation depending on available space and relevance.

For mathematical data, deterministic extraction should produce compact representations wherever possible to avoid summarization errors.

## Proposed allocation

Assuming a 32k-token context budget available to the builder:

| Section | Tokens |
|---|---:|
| System instructions and action schemas | 3,000 |
| Original task and constraints | 1,000 |
| Current plan | 2,000 |
| Relevant mathematical knowledge | 7,000 |
| Recent trajectory | 6,000 |
| Latest observation | 3,000 |
| Workspace inventory | 2,000 |
| Failed approaches | 2,000 |
| Research sources | 3,000 |
| Buffer | 3,000 |
| **Total** | **32,000** |

The model's generation allowance should be reserved separately from this input budget.

I'd make these allocations flexible. If the current task has no external research sources, those tokens can be redistributed.

## Selection algorithm

```python
def select_entries(
    candidates: list[MemoryEntry],
    budget: int,
) -> list[SelectedEntry]:

    selected = []

    candidates.sort(
        key=lambda entry: entry.score,
        reverse=True,
    )

    for entry in candidates:

        for representation in entry.representations():

            if representation.tokens <= budget:

                selected.append(representation)

                budget -= representation.tokens
                break

    return selected
```

For the actual implementation, I'd first reserve space for mandatory entries and critical dependencies, then fill the remaining space with ranked candidates. Afterward, upgrade particularly relevant entries from compact to full representations when space permits.

# 8. Phase-aware context selection

This is something I'd definitely introduce for a research agent.

The relevance of different memory categories changes depending on what the agent is currently doing.

```python
class ResearchPhase(StrEnum):
    PLANNING = "planning"
    EXPLORATION = "exploration"
    COMPUTATION = "computation"
    DEBUGGING = "debugging"
    VERIFICATION = "verification"
    SYNTHESIS = "synthesis"
```

| Memory category | Planning | Computation | Debugging | Verification | Synthesis |
|---|---|---|---|---|---|
| Original objective | High | High | High | High | High |
| Plan | High | Medium | Low | Medium | High |
| Knowledge | High | High | Medium | High | High |
| Recent code | Low | High | High | High | Low |
| Execution errors | Low | Medium | High | Medium | Low |
| Workspace | Low | High | High | High | Low |
| Failed approaches | Medium | Medium | High | Medium | Low |
| Sources | High | Low | Low | Medium | High |
| Verification records | Low | Medium | Low | High | High |

For example, during debugging, the agent needs the exact code and traceback from the previous execution.

During final answer synthesis, it needs the conclusions, supporting evidence, references, and unresolved uncertainties.

### How do we determine the phase?

Initially through simple heuristics.

```python
def infer_phase(state: AgentState) -> ResearchPhase:

    if state.iteration == 0:
        return ResearchPhase.PLANNING

    if state.last_observation:
        if state.last_observation.status == "error":
            return ResearchPhase.DEBUGGING

    if state.pending_verification:
        return ResearchPhase.VERIFICATION

    if state.plan_completed:
        return ResearchPhase.SYNTHESIS

    return ResearchPhase.EXPLORATION
```

The model could also suggest its current phase through its structured decision.

I wouldn't make research phases a rigid state machine. The agent should be able to move freely between them.

---

# 9. Allow the agent to request specific memories

Even a well-designed retrieval algorithm will miss information occasionally.

I'd give the agent an explicit recall capability.

For example:

```python
class RecallMemory(BaseModel):
    type: Literal["recall_memory"]

    ids: list[str]
    query: str | None
```

The agent could request:

```json
{
  "type": "recall_memory",
  "ids": ["K12", "obs_8", "step_14"],
  "query": null
}
```

However, we can also support proactive recall within the existing decision schema.

```python
class AgentDecision(BaseModel):
    objective: str

    memory_update: MemoryUpdate

    next_context_requests: list[str]

    action: ExecuteCode | WebSearch | FinalAnswer
```

Example:

```json
{
  "objective": "Compute the eigenvalues",
  "memory_update": {
    "new_knowledge": [],
    "new_hypotheses": [],
    "new_subtasks": [],
    "completed_subtasks": [],
    "failed_approaches": []
  },
  "next_context_requests": [
    "K3",
    "K5",
    "obs_12"
  ],
  "action": {
    "type": "execute_code",
    "code": "print(A.eigenvalues())"
  }
}
```

The next context construction prioritizes those entries.

This allows the agent to influence its future context without spending another model call solely on memory retrieval.

I'd start with `next_context_requests` and add a dedicated recall action when we encounter cases where the agent genuinely needs more information before it can act.

# 10. The complete context builder

Putting everything together, I'd want the core implementation to look approximately like this.

```python
class ContextBuilder:

    def __init__(
        self,
        retriever: MemoryRetriever,
        ranker: MemoryRanker,
        budgeter: TokenBudgeter,
        renderer: ContextRenderer,
    ):
        self.retriever = retriever
        self.ranker = ranker
        self.budgeter = budgeter
        self.renderer = renderer

    def build(
        self,
        state: AgentState,
    ) -> ModelContext:

        # 1. Understand the current focus
        query = self.construct_query(state)

        # 2. Select mandatory information
        mandatory = self.get_mandatory_context(state)

        # 3. Retrieve relevant candidates
        candidates = self.retriever.retrieve(
            state.memory,
            query,
        )

        # 4. Expand knowledge dependencies
        candidates = self.expand_dependencies(
            candidates,
            state.memory,
        )

        # 5. Remove duplicates
        candidates = self.deduplicate(
            candidates,
            mandatory,
        )

        # 6. Rank candidates
        ranked = self.ranker.rank(
            candidates,
            query,
        )

        # 7. Apply token constraints
        selected = self.budgeter.select(
            mandatory=mandatory,
            candidates=ranked,
            phase=query.phase,
        )

        # 8. Construct final messages
        return self.renderer.render(
            mandatory=mandatory,
            selected=selected,
        )
```

I'd also return metadata describing how the context was constructed.

```python
class ContextMetadata(BaseModel):
    total_tokens: int
    available_tokens: int

    included_memory_ids: list[str]
    excluded_memory_ids: list[str]

    compressed_memory_ids: list[str]

    retrieval_scores: dict[str, float]
    section_token_counts: dict[str, int]
```

This is extremely useful for debugging the agent.

If the model produces an incorrect answer, we can investigate whether:

- It had access to the necessary knowledge.
- A critical assumption was omitted.
- A relevant observation was truncated.
- The retrieval algorithm selected unrelated information.
- The model misunderstood correctly retrieved information.

# 11. Example of the final constructed context

Suppose we're at iteration 18 of a research task.

The model might receive something like this:

```text
# User Objective

Determine whether the proposed numerical iteration
converges for the given matrix.

# Constraints

- Use exact arithmetic where possible.
- Provide mathematical justification.

# Current Plan

[completed] T1: Construct iteration matrix.
[completed] T2: Compute characteristic polynomial.
[completed] T3: Determine eigenvalues.
[active]    T4: Establish convergence.
[pending]   T5: Verify using numerical experiments.

# Relevant Knowledge

[K1] The iteration is x_(k+1) = Ax_k + b.

[K3] Matrix A is a real 3x3 matrix.
Evidence: obs_4.

[K7] Eigenvalues of A are 2/5, 7/10, 9/10.
Evidence: obs_16.

# Active Hypotheses

[H2] The iteration converges for every initial vector.

# Previous Failed Approaches

[F1] Direct symbolic computation of A^n exceeded
the execution timeout.

# Sandbox Workspace

Generation: 1

A             SageMath Matrix, 3x3
b             SageMath Vector
eigenvalues   List, 3 elements

# Previous Action

print(max(abs(v) for v in eigenvalues))

# Latest Observation

Execution successful.
Output: 9/10

# Remaining Budget

Iterations: 12
Tool calls: 10
Available execution time: 245 seconds

# Instruction

Select the next action and provide any updates
to working memory.
```

Notice how the agent has enough information to continue without receiving all 18 previous iterations.

# 12. Proposed directory structure

I'd probably give context management its own module, since it's becoming an important subsystem.

```text
src/
├── context/
│   ├── __init__.py
│   ├── builder.py
│   ├── query.py
│   ├── retrieval.py
│   ├── ranking.py
│   ├── dependencies.py
│   ├── budget.py
│   ├── compact.py
│   └── renderer.py
│
├── memory/
│   ├── working.py
│   ├── knowledge.py
│   ├── trajectory.py
│   ├── workspace.py
│   └── store.py
│
├── types/
│   ├── context.py
│   └── memory.py
│
├── loop/
├── sandbox/
├── verif/
└── web/
```

The responsibilities remain clear.

- **Memory manager** determines what is stored.
- **Context builder** determines what is retrieved.
- **Context renderer** determines how it is presented.
- **Agent loop** determines when it is constructed.

---

# 13. What I would actually implement first

I wouldn't implement the entire scoring pipeline immediately.

### V1 — Deterministic selection

- Always include task and constraints.
- Include current plan and active subtask.
- Include the latest observation.
- Include the previous five iterations within budget.
- Include knowledge associated with the current subtask.
- Include direct knowledge dependencies.
- Include active hypotheses and contradictions.
- Include compact workspace inventory.
- Include relevant failed approaches.
- Enforce token limits.

### V2 — Intelligent retrieval

- Weighted relevance ranking.
- Recursive dependency retrieval.
- Entity matching.
- Phase-aware context allocation.
- Explicit memory recall.
- Multiple memory representations.
- Context selection diagnostics.

### V3 — Semantic retrieval

- Embeddings.
- Hybrid lexical and semantic search.
- Cross-session knowledge retrieval.
- Learned relevance ranking.
- Adaptive context allocation based on evaluation results.

---

**My strongest recommendation is to make memory relationships explicit from the beginning.**

If every computation, hypothesis, knowledge entry, failure, and verification record is associated with a subtask and its relevant dependencies, context retrieval becomes relatively straightforward.

For a mathematical research agent, I'd prioritize retrieval signals in this order:

1. Explicitly requested information.
2. Mathematical and logical dependencies.
3. Current subtask relevance.
4. Active hypotheses and contradictions.
5. Referenced computational objects.
6. Recency.
7. Lexical and semantic similarity.

This gives us a useful context management system without requiring a vector database, embedding model, or additional LLM calls.