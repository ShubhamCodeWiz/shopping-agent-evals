import json
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import pytest
from groq import Groq, RateLimitError
from groq.types.chat import ChatCompletion
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.guardrail import validate_runtime
from agent.shopping_agent import run_agent
from agent.tools import TOOLS, quote_price
from shared.schemas import AgentOutput, Catalog, UserQuery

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
BAD = GOOD.model_copy(update={"claimed_final_price_inr": 1})


def reply(arguments: str, tool: str | None = None) -> ChatCompletion:
    calls = (
        [
            {
                "id": "call1",
                "type": "function",
                "function": {"name": tool, "arguments": arguments},
            }
        ]
        if tool
        else None
    )
    return ChatCompletion.model_validate(
        {
            "id": "mock",
            "object": "chat.completion",
            "created": 0,
            "model": "openai/gpt-oss-120b",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls" if tool else "stop",
                    "message": {
                        "role": "assistant",
                        "content": None if tool else arguments,
                        "tool_calls": calls,
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }
    )


def submit(output: AgentOutput) -> ChatCompletion:
    return reply(output.model_dump_json(), "submit_recommendation")


QUOTE = reply('{"product_id":"fk-m35-8","coupon_code":"galaxy7"}', "quote_price")


def test_v1() -> None:
    client = Mock()
    client.create.return_value = reply(GOOD.model_dump_json())
    result = run_agent(QUERY, CATALOG, client=client)
    assert result.output == GOOD and result.version == "v1"
    assert result.api_calls == client.create.call_count == 1
    assert result.total_tokens == 12 and result.latency_ms >= 0
    assert result.guardrail_retries == 0
    request = client.create.call_args.kwargs
    assert "tools" not in request
    assert request["model"] == "openai/gpt-oss-120b"
    assert request["reasoning_effort"] == "low" and request["temperature"] == 0
    assert request["response_format"]["json_schema"] == {
        "name": "AgentOutput",
        "strict": False,
        "schema": AgentOutput.model_json_schema(),
    }


def test_v1_rejects_malformed_output_without_retry() -> None:
    client = Mock()
    client.create.return_value = reply(
        '{"reasoning":"ok","claimed_final_price_inr":"1"}'
    )
    with pytest.raises(ValidationError):
        run_agent(QUERY, CATALOG, client=client)
    client.create.assert_called_once()


@pytest.mark.parametrize("last", [GOOD, BAD])
def test_v2_quote_and_single_retry(last: AgentOutput) -> None:
    client = Mock()
    client.create.side_effect = [QUOTE, submit(BAD), submit(last)]
    result = run_agent(QUERY, CATALOG, "v2", client)
    assert result.output == last and result.version == "v2"
    assert result.api_calls == client.create.call_count == 3
    assert result.guardrail_retries == 1 and result.total_tokens == 36
    request = client.create.call_args.kwargs
    assert request["tools"] == TOOLS[1:]
    assert TOOLS[1]["function"]["parameters"] == AgentOutput.model_json_schema()
    messages = request["messages"]
    assert json.loads(messages[-3]["content"]) == {
        "eligible": True,
        "final_price_inr": 15810,
    }
    assert json.loads(messages[-1]["content"]) == validate_runtime(QUERY, BAD, CATALOG)


def test_v2_schema_retry() -> None:
    client = Mock()
    client.create.side_effect = [
        reply('{"unknown":true}', "submit_recommendation"),
        submit(GOOD),
    ]
    result = run_agent(QUERY, CATALOG, "v2", client)
    assert result.output == GOOD and result.guardrail_retries == 1


def test_v2_step_limit() -> None:
    client = Mock()
    client.create.return_value = QUOTE
    with pytest.raises(RuntimeError, match="four steps"):
        run_agent(QUERY, CATALOG, "v2", client)
    assert client.create.call_count == 4


def test_runtime_does_not_grade_optimality_or_abstention() -> None:
    query = QUERY.model_copy(update={"budget_inr": 20000})
    expensive = GOOD.model_copy(
        update={"applied_coupon_code": None, "claimed_final_price_inr": 16999}
    )
    assert validate_runtime(query, expensive, CATALOG) == []
    assert validate_runtime(query, AgentOutput(reasoning="No match"), CATALOG) == []
    errors = validate_runtime(QUERY, expensive, CATALOG)
    assert len(errors) == 1 and "16000" in errors[0]


@pytest.mark.parametrize(
    ("product", "code", "error"),
    [
        ("am-m35-6", "GALAXY7", "RAM"),
        ("cr-m35-8", None, "out of stock"),
        ("missing", None, "Unknown product"),
        ("fk-m35-8", "fake", "Unknown coupon"),
        ("fk-m35-8", "OLD50", "expired"),
    ],
)
def test_runtime_errors(product: str, code: str | None, error: str) -> None:
    output = GOOD.model_copy(
        update={"recommended_product_id": product, "applied_coupon_code": code}
    )
    errors = validate_runtime(QUERY, output, CATALOG)
    assert error in errors[0]
    if error != "RAM":
        quote = json.loads(quote_price(product, code, query=QUERY, catalog=CATALOG))
        assert quote["eligible"] is False and error in quote["reason"]


@pytest.mark.parametrize("limited", [1, 3])
def test_rate_limit(limited: int) -> None:
    attempts = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts <= limited:
            return httpx.Response(
                429, headers={"retry-after": "2"}, json={"error": "busy"}
            )
        return httpx.Response(200, json=reply(GOOD.model_dump_json()).model_dump())

    with (
        Groq(
            api_key="fake",
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        ) as client,
        patch("agent.shopping_agent.time.sleep") as sleep,
    ):
        if limited == 1:
            result = run_agent(QUERY, CATALOG, client=client)
            assert result.api_calls == attempts == 2
            sleep.assert_called_once_with(2)
        else:
            with pytest.raises(RateLimitError):
                run_agent(QUERY, CATALOG, client=client)
            assert attempts == 3 and sleep.call_count == 2
