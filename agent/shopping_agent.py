import os
from dataclasses import dataclass
from time import monotonic_ns
from typing import Literal

from dotenv import load_dotenv
from pydantic_ai import (
    Agent,
    ModelRetry,
    NativeOutput,
    RunContext,
    UsageLimits,
)
from pydantic_ai.models import Model
from pydantic_ai.models.groq import GroqModel, GroqModelSettings
from pydantic_ai.providers.groq import GroqProvider

from shared.schemas import AgentOutput, AgentRunResult, Catalog, UserQuery

from .guardrail import validate_runtime
from .tools import quote_price_for_query


@dataclass
class ShoppingDeps:
    query: UserQuery
    catalog: Catalog
    guardrail_retries: int = 0


INSTRUCTIONS = (
    "Choose the cheapest in-stock phone meeting all requirements within budget "
    "after at most one eligible coupon. Check card, brand, store, expiry and minimum "
    "cart value. Floor percentage discounts before applying caps. Use integer INR. "
    "If none qualifies, return null product, coupon and price. Give a short reason."
)
SETTINGS = GroqModelSettings(groq_reasoning_effort="low", temperature=0)

v1_agent = Agent(
    deps_type=ShoppingDeps,
    output_type=NativeOutput(AgentOutput),
    instructions=INSTRUCTIONS,
    model_settings=SETTINGS,
    retries=0,
)
v2_agent = Agent(
    deps_type=ShoppingDeps,
    output_type=AgentOutput,
    instructions=INSTRUCTIONS
    + " Verify prices and coupon eligibility with quote_price before recommending.",
    model_settings=SETTINGS,
    retries=1,
)


@v2_agent.tool
async def quote_price(
    ctx: RunContext[ShoppingDeps], product_id: str, coupon_code: str | None = None
) -> dict[str, object]:
    """Always verify prices and coupons before finalizing a recommendation.

    Call in parallel for multiple candidates. Pass None for the no-coupon price.
    """
    return quote_price_for_query(
        product_id, coupon_code, ctx.deps.query, ctx.deps.catalog
    )


@v2_agent.output_validator
async def check_output(
    ctx: RunContext[ShoppingDeps], output: AgentOutput
) -> AgentOutput:
    errors = validate_runtime(ctx.deps.query, output, ctx.deps.catalog)
    if errors and ctx.deps.guardrail_retries < 1:
        ctx.deps.guardrail_retries += 1
        raise ModelRetry("Correct these issues:\n- " + "\n- ".join(errors))
    return output


def run_agent(
    query: UserQuery,
    catalog: Catalog,
    version: Literal["v1", "v2"] = "v1",
    model: Model | str | None = None,
) -> AgentRunResult:
    start = monotonic_ns()
    if model is None:
        load_dotenv()
        model = GroqModel(
            "openai/gpt-oss-120b",
            provider=GroqProvider(api_key=os.environ["GROQ_API_KEY"]),
        )

    deps = ShoppingDeps(query, catalog)
    visible = catalog
    if version == "v2":
        visible = Catalog(
            products=[p for p in catalog.products if p.in_stock],
            coupons=catalog.coupons,
        )
    prompt = f"Query {query.model_dump_json(exclude_none=True)}\nCatalog {visible.model_dump_json(exclude_none=True)}"
    agent = v1_agent if version == "v1" else v2_agent
    result = agent.run_sync(
        prompt, deps=deps, model=model, usage_limits=UsageLimits(request_limit=4)
    )
    return AgentRunResult(
        output=result.output,
        version=version,
        api_calls=result.usage.requests,
        total_tokens=result.usage.total_tokens,
        latency_ms=(monotonic_ns() - start) // 1_000_000,
        guardrail_retries=deps.guardrail_retries,
    )
