# app/core/config.py
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """全局配置。字段名与 .env 的环境变量名大小写不敏感对应(LLM_BASE_URL → llm_base_url)。"""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_base_url: str
    llm_api_key: str
    llm_model: str
    history_token_budget: int = 3000
    llm_temperature: float = 0.7


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
