from pydantic import ConfigDict, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt

from src.types.memory import Record
from src.types.state import AgentState, StopReason, Usage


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
    search_limit: PositiveInt = 5
    max_retries: NonNegativeInt = 2
    retry_delay: NonNegativeFloat = 0.5
    reflect_after: PositiveInt = 5
    repeat_after: PositiveInt = 3
    change_after_errors: PositiveInt = 2
    pricing: Pricing | None = None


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
