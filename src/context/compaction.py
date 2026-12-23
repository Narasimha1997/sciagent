from src.context.budget import ContextBudgetError, ContextPolicy
from src.context.conversation import Conversation, Message
from src.context.renderer import data, decision, observation
from src.context.retrieval import records
from src.memory import MemoryManager, WorkingMemory
from src.memory.context import knowledge_order
from src.types.actions import AgentStep, FinalAnswer
from src.types.memory import Record, Refs


class ResearchSummary(Record):
    current_objective: str
    completed_subtasks: Refs
    pending_subtasks: Refs
    established_knowledge_ids: Refs
    active_hypothesis_ids: Refs
    important_assumptions: Refs
    unresolved_questions: Refs
    failed_approach_ids: Refs
    relevant_workspace_items: Refs
    relevant_source_ids: Refs
    pending_verifications: Refs
    refuted_ids: Refs
    disputed_ids: Refs
    next_objective: str


def summarize(state: WorkingMemory) -> ResearchSummary:
    active = state.active_subtask
    pending = [t for t in state.plan if t.status in {"pending", "in_progress", "blocked"}]
    ready = {t.id for t in state.plan if t.status == "completed"}
    focus = active or next(
        (t for t in pending if t.status == "pending" and ready.issuperset(t.dependencies)), None
    )
    entries = state.knowledge.values()
    last = state.trajectory[-1].action.action if state.trajectory else None
    return ResearchSummary(
        current_objective=state.task.objective,
        completed_subtasks=tuple(t.id for t in state.plan if t.id in ready),
        pending_subtasks=tuple(t.id for t in pending),
        established_knowledge_ids=tuple(k.id for k in entries if k.status == "supported"),
        active_hypothesis_ids=tuple(
            k.id
            for k in entries
            if k.kind == "hypothesis" and k.status in {"unverified", "disputed"}
        ),
        important_assumptions=tuple(k.id for k in entries if k.kind == "assumption"),
        unresolved_questions=last.unresolved if isinstance(last, FinalAnswer) else (),
        failed_approach_ids=tuple(f.id for f in state.failures),
        relevant_workspace_items=tuple(
            i.name
            for i in state.workspace.values()
            if i.available and i.session_generation == state.session_generation
        ),
        relevant_source_ids=tuple(state.sources),
        pending_verifications=tuple(
            k.id for k in entries if k.status in {"unverified", "disputed"}
        ),
        refuted_ids=tuple(k.id for k in entries if k.status == "refuted"),
        disputed_ids=tuple(k.id for k in entries if k.status == "disputed"),
        next_objective=focus.description if focus else state.task.objective,
    )


def checkpoint(state: WorkingMemory, through_step: int) -> tuple[Message, set[str]]:
    required = {
        k.id: k.model_dump(mode="json")
        for k in state.knowledge.values()
        if k.kind == "assumption" or k.status in {"disputed", "refuted"}
    }
    if active := state.active_subtask:
        required[active.id] = active.model_dump(mode="json")
    message = data(
        "checkpoint",
        generation=state.session_generation,
        through_step=through_step,
        critical=required,
    )
    return message, set(required)


def compact_action(view: Conversation, step: AgentStep, number: int, remaining: int) -> Message:
    action = decision(step)
    if view.cost(action) > remaining // 2:
        return Message(role="assistant", content=f"See step-{number} for the recorded action.")
    return action


def reconstruct(
    previous: Conversation, memory: MemoryManager, state: WorkingMemory, policy: ContextPolicy
) -> tuple[Conversation, ResearchSummary]:
    view = Conversation(previous.prefix, previous.count)
    summary = summarize(state)
    index = dict(records(state))
    required, critical = checkpoint(state, len(state.trajectory))
    view.append(required)
    if view.tokens > policy.hard_limit:
        raise ContextBudgetError("Critical research state cannot fit alongside the task")

    target = int(policy.capacity * policy.compression_threshold)
    pairs: list[tuple[Message, Message]] = []
    remaining = policy.hard_limit - view.tokens
    start = max(0, len(state.trajectory) - policy.retained_recent_steps)
    for step in reversed(state.trajectory[start:]):
        action = compact_action(view, step.action, step.step_id, remaining)
        available = min(policy.observation_limit(target), remaining - view.cost(action))
        try:
            result = observation(view, step, memory.observation(step.observation_id), available)
        except ContextBudgetError:
            if not pairs:
                raise
            break
        cost = view.cost(action, result)
        if pairs and policy.hard_limit - remaining + cost > target:
            break
        pairs.append((action, result))
        remaining -= cost

    recent_cost = policy.hard_limit - remaining - view.tokens
    budget = max(view.tokens, target - recent_cost)
    summary_data = summary.model_dump(mode="json", exclude={"current_objective"})
    full = data("research_summary", **{k: v for k, v in summary_data.items() if v})
    if view.tokens + view.cost(full) <= budget:
        view.append(full)
    else:
        compact = data("research_summary", partial=True, next_objective=summary.next_objective)
        if view.tokens + view.cost(compact) <= budget:
            view.append(compact)

    order = [k.id for k in knowledge_order(state, ())]
    order.extend((*summary.pending_subtasks, *reversed(summary.failed_approach_ids), *index))
    for ref in dict.fromkeys(order):
        if ref in critical:
            continue
        item = data("memory", id=ref, value=index[ref].model_dump(mode="json"))
        if view.tokens + view.cost(item) <= budget:
            view.append(item)
    for pair in reversed(pairs):
        view.append(*pair)
    return view, summary
