from src.loop.budget import LoopPolicy, final_reserve, finish_calls
from src.memory import MemoryManager, WorkingMemory
from src.types.actions import AgentStep, DocumentAction, ExecuteCode, VerifyClaim
from src.types.state import AgentState


def duplicate(memory: MemoryManager, decision: AgentStep) -> str | None:
    state = memory.state
    action = decision.action
    if isinstance(action, ExecuteCode) and not action.rerun:
        for step in reversed(state.trajectory):
            previous = step.action.action
            if step.session_generation != state.session_generation:
                break
            if isinstance(previous, ExecuteCode):
                if previous.code.rstrip() == action.code.rstrip():
                    result = memory.observation(step.observation_id)
                    if result.status == "success" and not result.truncated:
                        return (
                            f"Reuse {step.observation_id} from the identical successful cell. "
                            "Set rerun=true only if repeating it intentionally."
                        )
                break
    if isinstance(action, DocumentAction | VerifyClaim) and state.trajectory:
        last = state.trajectory[-1]
        if (
            action == last.action.action
            and memory.observation(last.observation_id).status == "success"
        ):
            return (
                f"Reuse {last.observation_id} and cite its original evidence. "
                "Choose a new query, page, offset or check to obtain additional evidence."
            )
    return None


def guidance(
    state: AgentState, memory: WorkingMemory, policy: LoopPolicy, seconds: int
) -> dict[str, object]:
    usage, budget = state.usage, state.budget
    remaining = min(
        budget.max_model_calls - usage.model_calls,
        budget.max_iterations - usage.iterations + 1,
    )
    tools = budget.max_tool_calls - usage.tool_calls
    tokens = budget.max_output_tokens - usage.output_tokens
    passages = [s.id for s in memory.sources.values() if s.location]
    cells = state.progress.calculations
    supported = [k.id for k in memory.knowledge.values() if k.status == "supported"]
    conflicts = [k.id for k in memory.knowledge.values() if k.status in {"refuted", "disputed"}]
    if (
        remaining <= finish_calls(budget, policy)
        or not tools
        or tokens <= 2 * final_reserve(budget, policy)
        or seconds < 5
    ):
        mode = "finish"
        advice = "Return final_answer now. Report any missing requested result in unresolved."
    elif state.feedback or state.progress.stagnant >= policy.reflect_after:
        mode = "replan"
        advice = "Address the specific gap. Change approach or finish with supported results."
    elif passages and cells or supported:
        mode = "synthesize"
        advice = (
            "Check coverage of requested outputs. Finish if complete, otherwise target one gap."
        )
    elif cells or passages:
        mode = "review"
        advice = (
            "Reuse existing evidence. Verify uncertain claims or obtain only missing evidence."
        )
    else:
        mode = "investigate"
        advice = "Gather original evidence for the next requested result."
    return {
        "mode": mode,
        "advice": advice,
        "passages": passages[-6:],
        "calculations": cells[-5:],
        "supported": supported[-5:],
        "conflicts": conflicts[-5:],
        "strict_verification": policy.require_verified_claims,
        "atol": policy.absolute_tolerance,
        "rtol": policy.relative_tolerance,
    }
