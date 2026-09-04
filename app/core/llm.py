# app/core/llm.py
from langchain_openai import ChatOpenAI

from app.core.config import Settings


def get_chat_model(settings: Settings, temperature: float | None = None) -> ChatOpenAI:
    """唯一构造模型实例的地方。任何 OpenAI 兼容上游都从这里出。

    temperature=None → 用 settings.llm_temperature;提取链必须显式传 0(spec §5.3)。
    """
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature if temperature is None else temperature,
        timeout=60,
        max_retries=2,
    )
