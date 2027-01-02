import os

from openai import AsyncOpenAI
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider


def build_model() -> Model | str:
    model_name = os.getenv("LLM_MODEL", "").strip()
    if not model_name:
        raise ValueError("LLM_MODEL must be set to a PydanticAI model name.")

    base_url = os.getenv("LLM_BASE_URL", "").strip()
    if not base_url:
        return model_name

    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        raise ValueError("LLM_API_KEY must be set when LLM_BASE_URL is configured.")

    client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0)
    return OpenAIChatModel(
        model_name,
        provider=OpenAIProvider(openai_client=client),
    )
