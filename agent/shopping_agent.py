import json
import os
import time
from email.utils import parsedate_to_datetime
from typing import Literal, Protocol

from dotenv import load_dotenv
from groq import Groq, RateLimitError
from groq.types.chat import (
    ChatCompletion,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)
from groq.types.chat.completion_create_params import ResponseFormat
from pydantic import ValidationError

from shared.schemas import AgentOutput, AgentRunResult, Catalog, UserQuery

from .guardrail import validate_runtime
from .tools import QUOTE_ARGS, TOOLS, quote_price, submit_recommendation

MODEL = "openai/gpt-oss-120b"
MAX_STEPS = 4
type Version = Literal["v1", "v2"]


class LLMClient(Protocol):
    def create(
        self,
        *,
        model: str,
        messages: list[ChatCompletionMessageParam],
        reasoning_effort: Literal["low"],
        temperature: int,
        response_format: ResponseFormat = ...,
        tools: list[ChatCompletionToolParam] = ...,
        tool_choice: Literal["required"] = ...,
        parallel_tool_calls: bool = ...,
    ) -> ChatCompletion: ...


def _request(
    client: LLMClient,
    messages: list[ChatCompletionMessageParam],
    version: Version,
    submit_only: bool,
) -> ChatCompletion:
    if version == "v1":
        return client.create(
            model=MODEL,
            messages=messages,
            reasoning_effort="low",
            temperature=0,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "AgentOutput",
                    "schema": AgentOutput.model_json_schema(),
                    "strict": False,
                },
            },
        )
    return client.create(
        model=MODEL,
        messages=messages,
        reasoning_effort="low",
        temperature=0,
        tools=TOOLS[1:] if submit_only else TOOLS,
        tool_choice="required",
        parallel_tool_calls=False,
    )


def _retry_delay(error: RateLimitError) -> float:
    value = error.response.headers.get("retry-after", "1")
    try:
        return max(0, float(value))
    except ValueError:
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            return 1


def run_agent(
    query: UserQuery,
    catalog: Catalog,
    version: Version = "v1",
    client: LLMClient | Groq | None = None,
) -> AgentRunResult:
    start = time.monotonic_ns()
    if client is None:
        load_dotenv()
        client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=0)
    completions: LLMClient = (
        client.with_options(max_retries=0).chat.completions
        if isinstance(client, Groq)
        else client
    )

    instructions = (
        "Choose the cheapest in-stock listing meeting all query requirements within budget after "
        "at most one valid coupon. Check store, brand, card, expiry and minimum sticker price. "
        "Floor percentage discounts then apply the cap. Use integer INR. If none qualifies, "
        "set product, coupon and price to null. Give a short reason. "
    )
    instructions += (
        "Return only AgentOutput JSON."
        if version == "v1"
        else "Use quote_price to verify a deal, then submit_recommendation. Correct any errors on resubmission. Finish within four calls."
    )
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": instructions},
        {
            "role": "user",
            "content": f"Query {query.model_dump_json(exclude_none=True)}\nCatalog {catalog.model_dump_json(exclude_none=True)}",
        },
    ]
    api_calls = tokens = retries = 0
    for step in range(1, MAX_STEPS + 1):
        submit_only = retries > 0 or step == MAX_STEPS
        for attempt in range(3):
            api_calls += 1
            try:
                response = _request(completions, messages, version, submit_only)
                break
            except RateLimitError as error:
                delay = _retry_delay(error)
                if attempt == 2 or delay > 60:
                    raise
                time.sleep(delay)
        if response.usage:
            tokens += response.usage.total_tokens
        message = response.choices[0].message
        if version == "v1":
            output = AgentOutput.model_validate_json(message.content or "")
            break

        calls = message.tool_calls or []
        if len(calls) != 1:
            raise RuntimeError("Expected exactly one tool call per step")
        call = calls[0]
        name, args = call.function.name, call.function.arguments
        if name == "quote_price":
            if submit_only:
                raise RuntimeError("Expected submit_recommendation within four steps")
            try:
                params = QUOTE_ARGS.validate_json(args)
                result = quote_price(**params, query=query, catalog=catalog)
            except ValueError as exc:
                result = json.dumps({"eligible": False, "reason": str(exc)})
        elif name == "submit_recommendation":
            try:
                output = submit_recommendation(args)
            except ValidationError as exc:
                if submit_only:
                    raise
                errors = [str(exc)]
            else:
                errors = validate_runtime(query, output, catalog)
                if not errors or submit_only:
                    break
            retries += 1
            result = json.dumps(errors, ensure_ascii=False)
        else:
            raise RuntimeError(f"Unknown tool {name!r}")
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": name, "arguments": args},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": call.id, "content": result},
            ]
        )
    else:
        raise RuntimeError("No submission within four steps")
    return AgentRunResult(
        output=output,
        version=version,
        api_calls=api_calls,
        total_tokens=tokens,
        latency_ms=(time.monotonic_ns() - start) // 1_000_000,
        guardrail_retries=retries,
    )
