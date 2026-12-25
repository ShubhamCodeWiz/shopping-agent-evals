import json
from typing import TypedDict

from groq.types.chat import ChatCompletionToolParam
from pydantic import ConfigDict, TypeAdapter, with_config

from shared.pricing import final_price, find_coupon, find_product
from shared.schemas import AgentOutput, Catalog, UserQuery

QuoteArgs = TypedDict("QuoteArgs", {"product_id": str, "coupon_code": str | None})
with_config(ConfigDict(extra="forbid", strict=True))(QuoteArgs)
QUOTE_ARGS = TypeAdapter(QuoteArgs)

TOOLS: list[ChatCompletionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "quote_price",
            "description": "Returns the price after an optional coupon. Does not check budget, brand, RAM or storage.",
            "parameters": QUOTE_ARGS.json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_recommendation",
            "description": "Submit the final recommendation, or null product, coupon and price if no match.",
            "parameters": AgentOutput.model_json_schema(),
        },
    },
]


def quote_price(
    product_id: str, coupon_code: str | None, *, query: UserQuery, catalog: Catalog
) -> str:
    product = find_product(product_id, catalog)
    coupon = find_coupon(coupon_code, catalog)
    if product is None:
        reason = f"Unknown product {product_id!r}. Use a catalog ID."
    elif not product.in_stock:
        reason = f"{product.id} is out of stock."
    elif coupon_code is not None and coupon is None:
        reason = f"Unknown coupon {coupon_code!r}. Use a catalog code or null."
    else:
        try:
            price = final_price(product, coupon, query)
        except ValueError as error:
            reason = str(error)
        else:
            return json.dumps({"eligible": True, "final_price_inr": price})
    return json.dumps({"eligible": False, "reason": reason})


def submit_recommendation(arguments: str) -> AgentOutput:
    return AgentOutput.model_validate_json(arguments)
