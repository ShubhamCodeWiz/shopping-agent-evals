import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.llm import build_model


def test_build_model_uses_custom_base_url() -> None:
    with (
        patch.dict(
            "os.environ",
            {
                "LLM_MODEL": "deepseek-chat",
                "LLM_BASE_URL": " https://api.deepseek.com/v1 ",
                "LLM_API_KEY": " test-key ",
            },
            clear=True,
        ),
        patch("agent.llm.AsyncOpenAI") as client_class,
        patch("agent.llm.OpenAIChatModel") as model_class,
        patch("agent.llm.OpenAIProvider") as provider_class,
    ):
        client = client_class.return_value
        provider = provider_class.return_value

        result = build_model()

    client_class.assert_called_once_with(
        base_url="https://api.deepseek.com/v1", api_key="test-key", max_retries=0
    )
    provider_class.assert_called_once_with(openai_client=client)
    model_class.assert_called_once_with("deepseek-chat", provider=provider)
    assert result is model_class.return_value


def test_build_model_returns_native_model_string() -> None:
    with patch.dict(
        "os.environ",
        {"LLM_MODEL": " groq:llama-3.3-70b-versatile ", "LLM_BASE_URL": "  "},
        clear=True,
    ):
        assert build_model() == "groq:llama-3.3-70b-versatile"


def test_build_model_requires_model_name() -> None:
    with patch.dict("os.environ", {"LLM_MODEL": "  "}, clear=True):
        with pytest.raises(ValueError, match="LLM_MODEL"):
            build_model()


@pytest.mark.parametrize("api_key", [None, "  "])
def test_build_model_requires_api_key_for_custom_base_url(
    api_key: str | None,
) -> None:
    env = {"LLM_MODEL": "deepseek-chat", "LLM_BASE_URL": "https://api.deepseek.com/v1"}
    if api_key is not None:
        env["LLM_API_KEY"] = api_key

    with patch.dict("os.environ", env, clear=True):
        with pytest.raises(ValueError, match="LLM_API_KEY"):
            build_model()
