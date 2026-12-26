import sys
from pathlib import Path
from unittest.mock import call, patch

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.guardrail import validate_runtime
from agent.shopping_agent import (
    V1_INSTRUCTIONS,
    V2_INSTRUCTIONS,
    _format_catalog,
    run_agent,
)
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
        assert _format_catalog(CATALOG) in prompt.content
        assert info.instructions == V1_INSTRUCTIONS
        assert not info.function_tools
        assert info.model_request_parameters.output_mode == "native"
        return ModelResponse(parts=[TextPart(BAD.model_dump_json())])

    result = run_agent(QUERY, CATALOG, model=FunctionModel(respond))
    assert isinstance(result, AgentRunResult)
    assert result.output == BAD and result.version == "v1"
    assert result.api_calls == 1 and result.guardrail_retries == 0
    assert result.total_tokens > 0 and result.latency_ms >= 0


def final_answer(info: AgentInfo, output: AgentOutput) -> ModelResponse:
    return ModelResponse(
        parts=[ToolCallPart(info.output_tools[0].name, output.model_dump())]
    )


@pytest.mark.parametrize("last", [GOOD, BAD])
def test_v2_quote_and_one_retry(last: AgentOutput) -> None:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        part = messages[-1].parts[-1]
        if len(messages) == 1:
            assert isinstance(part, UserPromptPart)
            assert isinstance(part.content, str)
            for product in CATALOG.products:
                assert (f"\n{product.id}|" in part.content) == product.in_stock
            assert info.instructions == V2_INSTRUCTIONS
            assert [tool.name for tool in info.function_tools] == ["quote_price"]
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "quote_price",
                        {"product_id": "fk-m35-8", "coupon_code": "galaxy7"},
                    )
                ]
            )
        if isinstance(part, ToolReturnPart) and part.tool_name == "quote_price":
            assert part.content == {"eligible": True, "final_price_inr": 15810}
            return final_answer(info, BAD)
        assert isinstance(part, ToolReturnPart) and part.outcome == "retried"
        assert isinstance(part.content, str)
        errors = validate_runtime(QUERY, BAD, CATALOG)
        assert len(errors) == 2 and all(error in part.content for error in errors)
        return final_answer(info, last)

    result = run_agent(QUERY, CATALOG, "v2", FunctionModel(respond))
    assert result.output == last and result.version == "v2"
    assert result.api_calls == 3 and result.guardrail_retries == 1


def test_v2_guardrail_sees_hidden_stock() -> None:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        part = messages[-1].parts[-1]
        if len(messages) > 1:
            assert isinstance(part, ToolReturnPart) and part.outcome == "retried"
            assert isinstance(part.content, str)
            assert "out of stock" in part.content
            return final_answer(info, GOOD)
        hidden = GOOD.model_copy(update={"recommended_product_id": "cr-m35-8"})
        return final_answer(info, hidden)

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
    assert calls == 5


def test_format_catalog() -> None:
    coupon = CATALOG.coupons[0].model_copy(
        update={"applicable_brands": ["Samsung", "Apple"]}
    )
    catalog = Catalog(
        products=[CATALOG.products[2]], coupons=[coupon, CATALOG.coupons[1]]
    )
    assert _format_catalog(catalog).splitlines() == [
        "Products (id|name|brand|store|price_inr|ram_gb|storage_gb|in_stock)",
        "cr-m35-8|Galaxy M35 5G|Samsung|Croma|14999|8|128|False",
        "Coupons (code|type|value|max_cap|min_cart|brands|stores|card|expired)",
        "SAVE500|flat|500|-|15000|Samsung,Apple|-|-|False",
        "HDFC10|percent|10|2000|10000|-|-|HDFC|False",
    ]


def test_live_setup_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(GOOD.model_dump_json())])

    model = FunctionModel(respond)
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    with (
        patch("agent.shopping_agent.logfire") as logfire,
        patch("agent.shopping_agent._logfire_ready", False),
        patch("agent.shopping_agent.load_dotenv") as load,
        patch("agent.shopping_agent.AsyncGroq") as client,
        patch("agent.shopping_agent.GroqProvider"),
        patch("agent.shopping_agent.GroqModel", return_value=model),
    ):
        run_agent(QUERY, CATALOG, model=model)
        load.assert_not_called()
        logfire.configure.assert_not_called()
        logfire.instrument_pydantic_ai.assert_not_called()
        run_agent(QUERY, CATALOG)
        run_agent(QUERY, CATALOG)
        client.assert_called_with(api_key="fake", max_retries=0)
        logfire.configure.assert_called_once_with(
            send_to_logfire="if-token-present", console=False
        )
        logfire.instrument_pydantic_ai.assert_called_once_with()


@pytest.mark.parametrize(("status", "delays"), [(429, [5, 5]), (500, [])])
def test_rate_limit_is_bounded(status: int, delays: list[int]) -> None:
    attempts = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        raise ModelHTTPError(status, "fake", "busy")

    with (
        patch("agent.shopping_agent.sleep") as sleep,
        pytest.raises(ModelHTTPError) as caught,
    ):
        run_agent(QUERY, CATALOG, model=FunctionModel(respond))
    assert caught.value.status_code == status and attempts == len(delays) + 1
    assert sleep.call_args_list == [call(delay) for delay in delays]


def test_rate_limit_recovers() -> None:
    errors = iter(
        [
            ModelHTTPError(
                429, "fake", "Try again in 1s", headers={"Retry-After": "45"}
            ),
            ModelHTTPError(429, "fake", "Please try again in 2.5s."),
        ]
    )

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if error := next(errors, None):
            raise error
        return ModelResponse(parts=[TextPart(GOOD.model_dump_json())])

    with patch("agent.shopping_agent.sleep") as sleep:
        assert run_agent(QUERY, CATALOG, model=FunctionModel(respond)).output == GOOD
    assert sleep.call_args_list == [call(30), call(2.5)]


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
