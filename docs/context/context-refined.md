Looking at how **OpenAI Codex, Claude Code, Cursor, and Anthropic Research** handle context in production, I'd actually simplify some of my previous recommendations.

A significant trend in modern agent architectures is giving the model more responsibility for discovering the context it needs, while the surrounding Python infrastructure manages persistence, accessibility, and context limits.

There are several interesting approaches worth adopting for our research agent.

# 1. How production systems manage context

| System | Primary approach | Relevant to our agent |
|---|---|---|
| OpenAI Codex | Append-only conversation history, prompt caching, compaction | Agent loop efficiency |
| Claude Code | Conversation history, persistent instructions, automatic compaction | Working memory |
| Cursor | Dynamic context discovery through files and tools | Computational results |
| Anthropic Research | External research memory, planning, specialized subagents | Long-running research |
| Aider | Graph-based ranking of dependencies | Mathematical knowledge retrieval |

These are publicly documented architectural techniques. The complete internal implementations of proprietary systems aren't public.

## 2. OpenAI Codex — Append-only context

Codex maintains conversation history in a way that allows previous model inputs to remain an exact prefix of subsequent inputs.

Conceptually:

```text
Iteration 1
┌──────────────────────────────────────┐
│ Instructions │ Tools │ User Query    │
└──────────────────────────────────────┘

Iteration 2
┌─────────────────────────────────────────────────┐
│ Instructions │ Tools │ User Query │ A1 │ O1     │
└─────────────────────────────────────────────────┘

Iteration 3
┌───────────────────────────────────────────────────────────┐
│ Instructions │ Tools │ User Query │ A1 │ O1 │ A2 │ O2     │
└───────────────────────────────────────────────────────────┘
```

`A` represents an action and `O` represents its observation.

The previous context remains stable, and new information is appended.

### Why this matters

**Prompt caching.**

When the beginning of subsequent model requests remains identical, the provider can reuse previously computed information. This can substantially reduce inference cost and latency.

OpenAI explicitly describes preserving the model-visible history, maintaining deterministic tool ordering, and appending environment updates to support caching.

Sources: [Unrolling the Codex agent loop](https://openai.com/index/unrolling-the-codex-agent-loop/) · [OpenAI's agent efficiency architecture](https://openai.com/index/gpt-5-6-frontier-intelligence-efficiency/) · [Prompt caching documentation](https://developers.openai.com/api/docs/guides/prompt-caching)

### What this changes for us

In my previous design, I suggested rebuilding the context from working memory every iteration.

```python
context = context_builder.build(state)
```

That approach gives us considerable control over relevance, but frequently rearranging earlier messages can destroy prompt cache reuse.

I'd revise the design to preserve an append-only context during normal execution and reconstruct it selectively when compaction or recovery becomes necessary.

---

# 3. Claude Code — Context compaction

Claude Code maintains a context window containing:

- Conversation history.
- System instructions.
- Project instructions.
- Tool calls and results.
- File contents.
- Loaded skills.
- Persistent memory.

As the context window approaches its limit, Claude Code automatically compacts the conversation into a summary.

```text
Before compaction

┌─────────────────────────────────────────┐
│ Instructions                            │
│ Original task                           │
│ Iteration 1                             │
│ Iteration 2                             │
│ ...                                     │
│ Iteration 45                            │
│ Iteration 46                            │
└─────────────────────────────────────────┘

After compaction (conceptual)

┌─────────────────────────────────────────┐
│ Instructions                            │
│ Original task                           │
│ Summary of previous investigation       │
│ Relevant retained information           │
│ Recent actions and observations         │
│                                         │
│          Available context              │
│                                         │
└─────────────────────────────────────────┘
```

Claude Code also persists conversation events to JSONL files, enabling session resumption and forking.

Sources: [How Claude Code works](https://code.claude.com/docs/en/how-claude-code-works) · [How Claude remembers your project](https://code.claude.com/docs/en/memory)

Anthropic describes three particularly useful techniques for long-running agents:

- Context compaction.
- Structured note-taking.
- Multi-agent architectures.

[Anthropic — Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

### What this means for us

We could maintain a persistent research notebook alongside the conversation.

```text
research/
├── objective.md
├── plan.md
├── findings.md
├── hypotheses.md
├── failed_approaches.md
├── experiments.md
└── references.md
```

These could be backed by our structured Pydantic models and rendered as Markdown when needed.

When compaction happens, important mathematical findings remain available independently of the conversation summary.

For a mathematical agent, this is especially important because lossy summarization can accidentally change:

- Mathematical assumptions.
- Inequalities.
- Quantifiers.
- Numerical precision.
- Domain restrictions.
- Proof conditions.

I'd preserve these as structured records with references to the original evidence.

---

# 4. Cursor — Dynamic context discovery

I find Cursor's approach particularly interesting for our project.

Cursor has publicly described a strategy called **dynamic context discovery**, where the agent receives enough information to locate relevant context and can retrieve additional details using tools.

For example, when a tool produces an extremely large response, Cursor stores the output in a file and allows the agent to inspect relevant portions.

[Cursor — Dynamic context discovery](https://cursor.com/blog/dynamic-context-discovery)

Consider our sandbox producing a large numerical result.

### Conventional approach

```text
Agent executes code
        │
        ▼
200,000 tokens of numerical output
        │
        ▼
Truncate output
        │
        ▼
Inject remaining output into context
```

### Dynamic context discovery

```text
Agent executes code
        │
        ▼
200,000 tokens of numerical output
        │
        ▼
Store result in workspace
        │
        ▼
Return metadata and preview
        │
        ▼
Agent selectively inspects result
```

An observation could look like this:

```json
{
  "status": "success",
  "summary": "Computed simulation results",
  "artifact": {
    "path": "/workspace/data/simulation.csv",
    "rows": 100000,
    "columns": 12,
    "size_mb": 18.4
  },
  "preview": "First five rows..."
}
```

The agent can subsequently execute:

```python
import numpy as np

data = np.loadtxt(
    "/workspace/data/simulation.csv",
    delimiter=",",
    skiprows=1,
)

print(data.shape)
print(data.mean(axis=0))
print(data.std(axis=0))
```

This is an excellent fit for CodeAct because **the agent already possesses a general-purpose mechanism for retrieving and transforming computational information through Python**.

We don't need separate retrieval tools for every kind of numerical data.

---

# 5. Anthropic Research — External working memory

Anthropic's production research system uses a lead research agent that plans an investigation and saves its plan into external memory. Specialized subagents conduct portions of the investigation and return their findings.

```text
                 Research Agent
                       │
              Persist Research Plan
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
      Researcher A Researcher B Researcher C
          │            │            │
          ▼            ▼            ▼
       Findings     Findings     Findings
          │            │            │
          └────────────┼────────────┘
                       ▼
                    Synthesis
                       │
                       ▼
                 Citation Review
```

The external memory allows the system to retain its research strategy across extended investigations and context limits.

[Anthropic — How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)

For our MVP, we can adopt the external working memory pattern with a single agent.

```text
Agent
  │
  ├── Conversation history
  │
  ├── Structured research memory
  │
  ├── Scientific sandbox
  │
  └── Persistent research artifacts
```

Each provides a different storage and retrieval mechanism.

---

# 6. Aider — Graph-based context retrieval

Aider is an interesting example where the deterministic ranking approach we discussed earlier is actually used.

Aider constructs a repository map and uses a dependency graph between source files to rank relevant portions of the codebase under a token budget.

[Aider — Repository map](https://aider.chat/docs/repomap.html)

For coding agents:

```text
Function A
    │
    ├── Function B
    │       │
    │       └── Class D
    │
    └── Function C
```

For our mathematical agent, the analogous structure would be:

```text
Definition
    │
    ├── Lemma 1
    │       │
    │       └── Intermediate Result
    │
    └── Lemma 2
            │
            ▼
         Theorem
```

This reinforces my recommendation to explicitly maintain knowledge dependencies.

However, I'd use graph-based retrieval selectively, particularly during proof verification, investigation resumption, and context reconstruction. There's little benefit in traversing the entire knowledge graph on every ordinary iteration.

---

# 7. The three context management strategies

We can broadly classify these approaches into three categories.

## Strategy A — Append and compact

```text
History + New Action + New Observation
                    │
                    ▼
              Context limit?
               /         \\
             No           Yes
             │             │
          Continue       Compact
```

**Advantages**

- Simple implementation.
- Strong conversational continuity.
- Good prompt caching opportunities.
- Minimal retrieval overhead.

**Disadvantages**

- Accumulation of irrelevant information.
- Potential information loss during compaction.
- Increasing context size.

## Strategy B — Retrieve and reconstruct

```text
          Working Memory
                 │
             Retrieval
                 │
              Ranking
                 │
              Context
```

**Advantages**

- Fine-grained relevance control.
- Predictable context size.
- Useful for large knowledge collections.

**Disadvantages**

- Retrieval can miss critical information.
- Reduced prompt cache reuse when earlier content changes.
- More engineering complexity.

## Strategy C — Agent-driven retrieval

```text
        Agent
          │
          ▼
   Need more information?
          │
          ▼
   Read / Search / Inspect
          │
          ▼
     Retrieve context
```

**Advantages**

- The agent can request exactly what it needs.
- Handles large external workspaces.
- Reduces unnecessary information injection.

**Disadvantages**

- Additional tool calls.
- The agent may overlook available information.
- Requires good tool design and discoverability.

## Comparison

| Property | Append and compact | Retrieve and reconstruct | Agent-driven |
|---|---|---|---|
| Implementation complexity | Low | High | Medium |
| Prompt caching | Excellent | Variable | Good |
| Retrieval precision | Variable | Depends on ranking | Depends on model |
| Additional model calls | Occasional | Often none | As needed |
| Long-running investigations | Good | Good | Good |
| Large scientific datasets | Poor alone | Moderate | Excellent |
| Mathematical dependencies | Moderate | Excellent | Good |

I'd combine all three.

---

# 8. What I'd now recommend for our agent

Having looked at these production implementations, I'd design our context architecture around **five layers**.

```text
┌─────────────────────────────────────────────┐
│ L1 — Stable Context                         │
│ Instructions, tools, original objective      │
├─────────────────────────────────────────────┤
│ L2 — Active Conversation                    │
│ Actions, observations, model responses       │
├─────────────────────────────────────────────┤
│ L3 — Structured Working Memory              │
│ Plan, hypotheses, findings, dependencies     │
├─────────────────────────────────────────────┤
│ L4 — Computational Workspace                │
│ Variables, files, code, datasets, plots      │
├─────────────────────────────────────────────┤
│ L5 — Persistent Research History            │
│ Complete trajectory, evidence, checkpoints   │
└─────────────────────────────────────────────┘
```

| Layer | Storage | Context inclusion |
|---|---|---|
| L1 | Configuration and task state | Always |
| L2 | In-memory conversation | Appended each iteration |
| L3 | Pydantic models + SQLite | Selectively |
| L4 | Sandbox + artifact store | On demand |
| L5 | SQLite + filesystem | On demand or recovery |

The model only sees selected portions of these layers.

# 9. How our actual loop would work

## Normal iteration

```text
           Existing Context
                  │
                  ▼
             LLM Decision
                  │
                  ▼
             Execute Action
                  │
                  ▼
          Store Full Observation
                  │
                  ▼
           Update Working Memory
                  │
                  ▼
         Append Bounded Observation
                  │
                  ▼
          Check Context Usage
                  │
                  ▼
            Next Iteration
```

No global context ranking or reconstruction is required during an ordinary iteration.

## When additional information is needed

The agent has access to recall operations.

```python
class RecallMemory(BaseModel):
    type: Literal["recall_memory"]

    ids: list[str]
    query: str | None
```

For example:

```json
{
  "type": "recall_memory",
  "ids": ["K14", "K18", "obs_12"],
  "query": null
}
```

The retrieved information is appended to the conversation.

## When context becomes large

```text
           Context Threshold
                   │
                   ▼
          Preserve Critical Facts
                   │
                   ▼
          Compact Old Trajectory
                   │
                   ▼
          Retrieve Active Knowledge
                   │
                   ▼
          Restore Current Plan
                   │
                   ▼
          Retain Recent Actions
                   │
                   ▼
          Construct Fresh Context
```

This is where the more sophisticated context builder from our previous discussion becomes useful.

---

# 10. Context pressure management

I'd introduce configurable thresholds based on available input context.

These are proposed starting values for our system.

| Context utilization | Behavior |
|---|---|
| 0–50% | Normal execution |
| 50–70% | Reduce large tool observations |
| 70–80% | Prefer compact representations for new results |
| 80–90% | Trigger context compaction |
| Above 90% | Reconstruct context before the next model request |

Always reserve adequate space for generation and incoming tool results.

```python
class ContextPolicy(BaseModel):
    max_input_tokens: int

    soft_threshold: float = 0.50
    compression_threshold: float = 0.70
    compaction_threshold: float = 0.80
    hard_threshold: float = 0.90

    retained_recent_steps: int = 5
    max_observation_tokens: int = 3000
```

# 11. What should compaction preserve?

For mathematical research, I'd have a dedicated structured compaction schema.

```python
class ResearchSummary(BaseModel):
    current_objective: str

    completed_subtasks: list[str]
    pending_subtasks: list[str]

    established_knowledge_ids: list[str]
    active_hypothesis_ids: list[str]

    important_assumptions: list[str]
    unresolved_questions: list[str]

    failed_approach_ids: list[str]

    relevant_workspace_items: list[str]
    relevant_source_ids: list[str]

    pending_verifications: list[str]

    next_objective: str
```

I'd preserve references to exact mathematical expressions and computational evidence in the authoritative store.

The compacted model context could then look like this:

```text
# Original Objective

Determine convergence of the iteration.

# Research Progress

Completed 4 of 6 subtasks.

# Established Results

K1: A is a real 3x3 matrix.
K2: The eigenvalues are 2/5, 7/10, 9/10.
K3: The spectral radius is 9/10.

# Remaining Work

- Establish theoretical convergence.
- Verify through numerical experiments.

# Failed Approaches

F1: Direct symbolic matrix exponentiation timed out.

# Available Workspace

A, b, eigenvalues, initial_vector

# Available Evidence

obs_8, obs_12, obs_16

# Recent Execution History

...
```

The agent can retrieve the original records whenever necessary.

---

# 12. Revised context builder architecture

I'd now separate the normal conversation management path from the context reconstruction path.

```text
src/
├── context/
│   ├── manager.py
│   ├── conversation.py
│   ├── budget.py
│   ├── compaction.py
│   ├── retrieval.py
│   └── renderer.py
│
├── memory/
│   ├── working.py
│   ├── knowledge.py
│   ├── trajectory.py
│   ├── workspace.py
│   └── store.py
```

The public interface could remain relatively simple.

```python
class ContextManager:

    def initialize(self, task: Task) -> None:
        ...

    def append_decision(
        self,
        decision: AgentDecision,
    ) -> None:
        ...

    def append_observation(
        self,
        observation: Observation,
    ) -> None:
        ...

    def needs_compaction(self) -> bool:
        ...

    async def compact(
        self,
        state: AgentState,
    ) -> None:
        ...

    def get_context(self) -> ModelContext:
        ...

    def token_usage(self) -> int:
        ...
```

Our agent loop then becomes:

```python
while state.running:

    if context.needs_compaction():
        await context.compact(state)

    decision = await model.decide(
        context.get_context()
    )

    context.append_decision(decision)

    memory.apply(decision.memory_update)

    observation = await executor.execute(
        decision.action
    )

    memory.record(observation)

    context.append_observation(observation)
```

The existing termination, validation, budgeting, and recovery mechanisms would surround this core.

---

# 13. What I would build for V1

| Feature | Include |
|---|---|
| Append-only active conversation | Yes |
| Stable prompt prefix | Yes |
| Token usage tracking | Yes |
| Structured working memory | Yes |
| Persistent research history | Yes |
| Automatic context compaction | Yes |
| Large output offloading | Yes |
| Explicit memory recall | Yes |
| Knowledge dependency tracking | Yes |
| Deterministic retrieval by ID | Yes |
| Weighted relevance scoring | Later |
| BM25 retrieval | Later |
| Vector embeddings | Later |
| Dedicated memory agent | Later |
| Learned context ranking | Later |

I'd also measure prompt cache hit rate, input token growth per iteration, compaction frequency, retrieval success, and the accuracy of answers before and after compaction.

---

**The biggest architectural change I'd make from our previous discussion is this:**

I wouldn't have the context builder predict everything the agent might need on every iteration.

I'd preserve conversation continuity, maintain structured external memory, make that memory discoverable through tools, and selectively reconstruct context when needed.

This approach follows several publicly documented production patterns while keeping our V1 implementation relatively simple. It's particularly well suited to our CodeAct agent because the sandbox itself already provides a powerful external computational memory and retrieval mechanism.