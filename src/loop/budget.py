from pydantic import ConfigDict, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt

from src.types.memory import Record
from src.types.state import AgentState, Budget, StopReason, Usage


class Pricing(Record):
    model_config = ConfigDict(allow_inf_nan=False)
    input_per_million: NonNegativeFloat
    output_per_million: PositiveFloat

    def cost(self, inputs: int, outputs: int) -> float:
        return (inputs * self.input_per_million + outputs * self.output_per_million) / 1e6


class LoopPolicy(Record):
    model_config = ConfigDict(allow_inf_nan=False)
    max_tokens_per_call: PositiveInt = 4096
    model_timeout: PositiveFloat = 120
    search_timeout: PositiveFloat = 30
    document_timeout: PositiveFloat = 30
    verification_timeout: PositiveFloat = 6
    absolute_tolerance: NonNegativeFloat = 1e-9
    relative_tolerance: NonNegativeFloat = 1e-9
    require_verified_claims: bool = False
    # Return an answer once if most claims could be rewritten in a checkable form.
    revise_claims: bool = False
    final_token_reserve: NonNegativeInt = 3000
    finish_calls: PositiveInt = 3
    search_limit: PositiveInt = 5
    max_retries: NonNegativeInt = 2
    max_transient_retries: NonNegativeInt = 5
    retry_delay: NonNegativeFloat = 1
    max_retry_delay: NonNegativeFloat = 30
    reflect_after: PositiveInt = 5
    repeat_after: PositiveInt = 3
    change_after_errors: PositiveInt = 2
    pricing: Pricing | None = None


def final_reserve(budget: Budget, policy: LoopPolicy) -> int:
    """Limit the final answer reserve to a fifth of the budget, but at least 1,024 tokens."""
    return min(policy.final_token_reserve, max(1024, budget.max_output_tokens // 5))


def finish_calls(budget: Budget, policy: LoopPolicy) -> int:
    """Keep calls to correct a rejected answer without consuming a small budget."""
    calls = min(budget.max_model_calls, budget.max_iterations)
    return min(policy.finish_calls, max(1, calls // 5))


def can_revise(state: AgentState, policy: LoopPolicy, remaining: float) -> bool:
    """Allow an optional revision only when it can't cost the run its answer."""
    b, u = state.budget, state.usage
    return (
        policy.revise_claims
        and b.max_cost_usd is None
        and min(b.max_model_calls - u.model_calls, b.max_iterations - u.iterations) >= 3
        and b.max_output_tokens - u.output_tokens >= 2 * final_reserve(b, policy)
        and remaining >= policy.model_timeout
    )


def exhausted(state: AgentState) -> StopReason | None:
    b, u = state.budget, state.usage
    if u.elapsed_seconds >= b.max_execution_seconds:
        return StopReason.TIME_LIMIT
    if u.output_tokens >= b.max_output_tokens:
        return StopReason.TOKEN_LIMIT
    if b.max_cost_usd is not None and (u.cost_usd or 0) >= b.max_cost_usd:
        return StopReason.COST_LIMIT
    if u.model_calls >= b.max_model_calls:
        return StopReason.MODEL_LIMIT
    if not state.retries and u.iterations >= b.max_iterations:
        return StopReason.MAX_ITERATIONS
    return None


def allowance(state: AgentState, policy: LoopPolicy, inputs: int) -> int:
    b, u = state.budget, state.usage
    limit = min(policy.max_tokens_per_call, b.max_output_tokens - u.output_tokens)
    reserve = final_reserve(b, policy)
    if (
        u.model_calls + 1 < b.max_model_calls
        and u.iterations < b.max_iterations
        and u.tool_calls < b.max_tool_calls
        and b.max_output_tokens - u.output_tokens > 2 * reserve
    ):
        limit = min(limit, b.max_output_tokens - u.output_tokens - reserve)
    if b.max_cost_usd is not None:
        if policy.pricing is None:
            raise ValueError("A cost budget requires host pricing")
        remaining = b.max_cost_usd - (u.cost_usd or 0) - policy.pricing.cost(inputs, 0)
        limit = min(limit, int(remaining * 1e6 / policy.pricing.output_per_million))
    return limit


def charge(
    usage: Usage, pricing: Pricing | None, inputs: int, outputs: int, estimated: bool
) -> Usage:
    return usage.model_copy(
        update={
            "model_calls": usage.model_calls + 1,
            "input_tokens": usage.input_tokens + inputs,
            "output_tokens": usage.output_tokens + outputs,
            "estimated_calls": usage.estimated_calls + int(estimated),
            "cost_usd": (usage.cost_usd or 0) + pricing.cost(inputs, outputs)
            if pricing
            else None,
        }
    )
