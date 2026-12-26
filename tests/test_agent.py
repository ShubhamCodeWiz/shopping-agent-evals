import sys
from pathlib import Path

import httpx
import pytest
from pydantic_ai import ModelHTTPError, UsageLimitExceeded
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.groq import GroqModel
from pydantic_ai.providers.groq import GroqProvider

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.guardrail import validate_runtime
from agent.shopping_agent import run_agent
from agent.tools import quote_price_for_query
from shared.schemas import AgentOutput, AgentRunResult, Catalog, UserQuery

CATALOG = Catalog.model_validate_json(
    (Path(__file__).resolve().parents[1] / "data/catalog.json").read_bytes()
)
QUERY = UserQuery(brand="Samsung", min_ram_gb=8, budget_inr=16000, user_cards=[])
GOOD = AgentOutput(
    recommended_product_id="fk-m35-8",
    applied_coupon_code="GALAXY7",
    claimed_final_price_inr=15810,
    reasoning="Fits the request",
)
BAD = AgentOutput(
    recommended_product_id="am-m35-6",
    claimed_final_price_inr=1,
    reasoning="Wrong variant",
)


def test_v1_full_catalog_and_no_guardrail() -> None:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = messages[0].parts[-1]
        assert isinstance(prompt, UserPromptPart) and isinstance(prompt.content, str)
        assert all(p.id in prompt.content for p in CATALOG.products)
        assert not info.function_tools
        assert info.model_request_parameters.output_mode == "native"
        return ModelResponse(parts=[TextPart(BAD.model_dump_json())])

    result = run_agent(QUERY, CATALOG, model=FunctionModel(respond))
    assert isinstance(result, AgentRunResult)
    assert result.output == BAD and result.version == "v1"
    assert result.api_calls == 1 and result.guardrail_retries == 0
    assert result.total_tokens > 0 and result.latency_ms >= 0


@pytest.mark.parametrize("last", [GOOD, BAD])
def test_v2_quote_and_one_retry(last: AgentOutput) -> None:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        part = messages[-1].parts[-1]
        if len(messages) == 1:
            assert isinstance(part, UserPromptPart)
            assert isinstance(part.content, str)
            for product in CATALOG.products:
                assert (f'"{product.id}"' in part.content) == product.in_stock
            assert [tool.name for tool in info.function_tools] == ["quote_price"]
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "quote_price",
                        {"product_id": "fk-m35-8", "coupon_code": "galaxy7"},
                    )
                ]
            )
        if isinstance(part, ToolReturnPart):
            assert part.content == {"eligible": True, "final_price_inr": 15810}
            return ModelResponse(parts=[TextPart(BAD.model_dump_json())])
        assert isinstance(part, UserPromptPart) and isinstance(part.content, str)
        errors = validate_runtime(QUERY, BAD, CATALOG)
        assert len(errors) == 2 and all(error in part.content for error in errors)
        return ModelResponse(parts=[TextPart(last.model_dump_json())])

    result = run_agent(QUERY, CATALOG, "v2", FunctionModel(respond))
    assert result.output == last and result.version == "v2"
    assert result.api_calls == 3 and result.guardrail_retries == 1


def test_v2_guardrail_sees_hidden_stock() -> None:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        part = messages[-1].parts[-1]
        if len(messages) > 1:
            assert isinstance(part, UserPromptPart) and isinstance(part.content, str)
            assert "out of stock" in part.content
            return ModelResponse(parts=[TextPart(GOOD.model_dump_json())])
        hidden = GOOD.model_copy(update={"recommended_product_id": "cr-m35-8"})
        return ModelResponse(parts=[TextPart(hidden.model_dump_json())])

    result = run_agent(QUERY, CATALOG, "v2", FunctionModel(respond))
    assert result.output == GOOD and result.guardrail_retries == 1


def test_v2_request_limit() -> None:
    calls = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(
            parts=[ToolCallPart("quote_price", {"product_id": "fk-m35-8"})]
        )

    with pytest.raises(UsageLimitExceeded):
        run_agent(QUERY, CATALOG, "v2", FunctionModel(respond))
    assert calls == 4


def test_rate_limit_is_bounded() -> None:
    attempts = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429, headers={"retry-after": "0.001"}, json={"error": {"message": "busy"}}
        )

    provider = GroqProvider(
        api_key="fake",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    with pytest.raises(ModelHTTPError) as caught:
        run_agent(
            QUERY, CATALOG, model=GroqModel("openai/gpt-oss-120b", provider=provider)
        )
    assert caught.value.status_code == 429 and attempts == 3


@pytest.mark.parametrize(
    ("coupon", "expected"),
    [
        (None, ["OnePlus", "RAM", "storage", "14999", "10000"]),
        ("missing", ["OnePlus", "RAM", "storage", "Unknown coupon"]),
        ("OLD50", ["OnePlus", "RAM", "storage", "expired"]),
    ],
)
def test_all_actionable_errors(coupon: str | None, expected: list[str]) -> None:
    query = UserQuery(
        brand="OnePlus",
        min_ram_gb=8,
        min_storage_gb=256,
        budget_inr=10000,
        user_cards=[],
    )
    output = BAD.model_copy(update={"applied_coupon_code": coupon})
    errors = validate_runtime(query, output, CATALOG)
    assert len(errors) == len(expected)
    assert all(word in message for word, message in zip(expected, errors, strict=True))


@pytest.mark.parametrize(
    ("product", "error"), [("missing", "Unknown product"), ("cr-m35-8", "out of stock")]
)
def test_unavailable_product_short_circuits(product: str, error: str) -> None:
    output = BAD.model_copy(
        update={"recommended_product_id": product, "applied_coupon_code": "unknown"}
    )
    errors = validate_runtime(QUERY, output, CATALOG)
    assert len(errors) == 1 and error in errors[0]
    quote = quote_price_for_query(product, None, QUERY, CATALOG)
    assert quote["eligible"] is False and error in str(quote["reason"])


def test_no_product_and_nonoptimal_deal() -> None:
    empty = AgentOutput(reasoning="No match")
    assert validate_runtime(QUERY, empty, CATALOG) == []
    for stray in [
        empty.model_copy(update={"claimed_final_price_inr": 0}),
        empty.model_copy(update={"applied_coupon_code": "missing"}),
    ]:
        assert len(validate_runtime(QUERY, stray, CATALOG)) == 1
    query = QUERY.model_copy(update={"budget_inr": 20000})
    expensive = GOOD.model_copy(
        update={"applied_coupon_code": None, "claimed_final_price_inr": 16999}
    )
    assert validate_runtime(query, expensive, CATALOG) == []
