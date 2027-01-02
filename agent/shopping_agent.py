import re
from dataclasses import dataclass
from time import monotonic_ns, sleep
from typing import Literal

import logfire
from dotenv import load_dotenv
from pydantic_ai import (
    Agent,
    ModelRetry,
    NativeOutput,
    RunContext,
    RunUsage,
    UsageLimits,
)
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from shared.schemas import AgentOutput, AgentRunResult, Catalog, UserQuery

from .guardrail import validate_runtime
from .llm import build_model
from .tools import eligible_deals_for_query


@dataclass
class ShoppingDeps:
    query: UserQuery
    catalog: Catalog
    guardrail_retries: int = 0


V1_INSTRUCTIONS = """Pick the cheapest in-stock product meeting every user requirement within budget after at most one valid coupon.
Rules:
- A coupon is valid only if not expired, sticker price >= min_cart_value_inr, and brand, store, and user card match when required.
- Percent discount = floor(price_inr * discount_value / 100), capped at max_discount_inr if set.
- Return integer INR. If no product qualifies within budget, set recommended_product_id, applied_coupon_code, and claimed_final_price_inr to null.
- Keep reasoning to 1-2 short sentences."""

V2_INSTRUCTIONS = """Pick the cheapest listed product meeting every user requirement within budget after at most one valid coupon.
Rules:
- Read the query fields from the user prompt and call eligible_deals once, passing budget_inr, brand, min_ram_gb, min_storage_gb, and user_cards as flat arguments. Use null for optional fields that are absent.
- The tool applies product requirements, stock, coupon eligibility, discount caps, and budget checks in Python, and returns up to five deals cheapest-first.
- Recommend the first returned deal and copy its exact product_id, coupon_code, and final_price_inr. Do not calculate or alter prices.
- If eligible_deals returns no deals, abstain: set recommended_product_id, applied_coupon_code, and claimed_final_price_inr to null/None.
- When abstaining, applied_coupon_code and claimed_final_price_inr must both be null/None, never 0.
- Keep reasoning to 1-2 short sentences."""

SETTINGS = ModelSettings(temperature=0)

v1_agent = Agent(
    deps_type=ShoppingDeps,
    output_type=NativeOutput(AgentOutput),
    instructions=V1_INSTRUCTIONS,
    model_settings=SETTINGS,
    retries=0,
)
v2_agent = Agent(
    deps_type=ShoppingDeps,
    output_type=AgentOutput,
    instructions=V2_INSTRUCTIONS,
    model_settings=SETTINGS,
    retries=3,
)







@v2_agent.tool
async def eligible_deals(
    ctx: RunContext[ShoppingDeps],
    budget_inr: int,
    brand: str | None = None,
    min_ram_gb: int | None = None,
    min_storage_gb: int | None = None,
    user_cards: list[str] | None = None,
) -> dict[str, object]:
    """
    Find the five cheapest eligible deals using the query fields passed as arguments.
    Use this tool instead of calculating prices or eligibility in the agent.
    """
    if brand is not None and brand.strip().casefold() in {"none", "null", ""}:
        brand = None
    query = UserQuery(
        budget_inr=budget_inr,
        brand=brand,
        min_ram_gb=min_ram_gb,
        min_storage_gb=min_storage_gb,
        user_cards=user_cards or [],
    )
    return eligible_deals_for_query(query, ctx.deps.catalog)


@v2_agent.output_validator
async def check_output(
    ctx: RunContext[ShoppingDeps], output: AgentOutput
) -> AgentOutput:
    errors = validate_runtime(ctx.deps.query, output, ctx.deps.catalog)
    if errors and ctx.deps.guardrail_retries < 1:
        ctx.deps.guardrail_retries += 1
        raise ModelRetry("Correct these issues:\n- " + "\n- ".join(errors))
    return output


def _format_catalog(catalog: Catalog) -> str:
    rows = ["Products (id|name|brand|store|price_inr|ram_gb|storage_gb|in_stock)"]
    rows.extend(
        f"{p.id}|{p.name}|{p.brand}|{p.store}|{p.price_inr}|{p.ram_gb}|{p.storage_gb}|{p.in_stock}"
        for p in catalog.products
    )
    rows.append("Coupons (code|type|value|max_cap|min_cart|brands|stores|card|expired)")
    for c in catalog.coupons:
        cap = "-" if c.max_discount_inr is None else str(c.max_discount_inr)
        brands = ",".join(c.applicable_brands or []) or "-"
        stores = ",".join(c.applicable_stores or []) or "-"
        rows.append(
            f"{c.code}|{c.discount_type}|{c.discount_value}|{cap}|{c.min_cart_value_inr}|"
            f"{brands}|{stores}|{c.required_card or '-'}|{c.is_expired}"
        )
    return "\n".join(rows)


_logfire_ready = False


def _setup_logfire() -> None:
    global _logfire_ready
    if not _logfire_ready:
        logfire.configure(send_to_logfire="if-token-present", console=False)
        logfire.instrument_pydantic_ai()
        _logfire_ready = True


def _retry_delay(error: ModelHTTPError) -> float:
    if error.retry_after is not None:
        return min(error.retry_after, 30)
    header = (error.headers or {}).get("retry-after", "").strip()
    if re.fullmatch(r"\d+\.\d+", header):
        return min(float(header), 30)
    match = re.search(
        r"(?:try again in|retry (?:in|after)|wait)\s+(\d+(?:\.\d+)?)\s*(ms|s|m)",
        str(error),
        re.IGNORECASE,
    )
    if not match:
        return 5
    unit = {"ms": 0.001, "s": 1, "m": 60}[match[2].lower()]
    return min(float(match[1]) * unit, 30)


def run_agent(
    query: UserQuery,
    catalog: Catalog,
    version: Literal["v1", "v2"] = "v1",
    model: Model | str | None = None,
) -> AgentRunResult:
    start = monotonic_ns()
    if model is None:
        load_dotenv()
        _setup_logfire()
        model = build_model()

    deps = ShoppingDeps(query, catalog)
    visible = catalog
    if version == "v2":
        visible = Catalog(
            products=[p for p in catalog.products if p.in_stock],
            coupons=[c for c in catalog.coupons if not c.is_expired],
        )

    prompt = (
        (
            f"{_format_catalog(visible)}\n"
            if version == "v1"
            else ""
        )
        + f"Query {query.model_dump_json(exclude_none=True)}"
    )

    agent = v1_agent if version == "v1" else v2_agent
    usage = RunUsage()

    with logfire.span("run_agent {version}", version=version):
        for attempt in range(3):
            try:
                result = agent.run_sync(
                    prompt,
                    deps=deps,
                    model=model,
                    usage=usage,
                    usage_limits=UsageLimits(request_limit=10),
                )
                break
            except ModelHTTPError as error:
                if error.status_code != 429 or attempt == 2:
                    raise
                print(f"[429 debug] headers={error.headers}")  # remove once limit is diagnosed
                sleep(_retry_delay(error))

    return AgentRunResult(
        output=result.output,
        version=version,
        api_calls=result.usage.requests,
        total_tokens=result.usage.total_tokens,
        input_tokens=result.usage.input_tokens or 0,
        cache_read_tokens=result.usage.cache_read_tokens or 0,
        latency_ms=(monotonic_ns() - start) // 1_000_000,
        guardrail_retries=deps.guardrail_retries,
    )
