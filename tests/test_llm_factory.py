# tests/test_llm_factory.py
from langchain_openai import ChatOpenAI

from app.core.config import Settings
from app.core.llm import get_chat_model


def _settings(**over):
    kw = {
        "_env_file": None,  # 封闭化:防真实 .env 串味(如 LLM_TEMPERATURE 覆盖断言值)
        "llm_base_url": "https://api.deepseek.com",
        "llm_api_key": "sk-test",
        "llm_model": "deepseek-chat",
        "llm_temperature": 0.7,  # 钉死默认值:_env_file=None 不挡 os.environ,环境变量会盖掉字段默认值
    }
    kw.update(over)
    return Settings(**kw)


def test_builds_chat_openai_with_env_triple():
    llm = get_chat_model(_settings())
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "deepseek-chat"
    assert llm.openai_api_base == "https://api.deepseek.com"
    assert llm.temperature == 0.7
    assert llm.request_timeout == 60
    assert llm.max_retries == 2


def test_temperature_override_for_extraction():
    llm = get_chat_model(_settings(), temperature=0)
    assert llm.temperature == 0


def test_model_override_for_judge():
    s = _settings()
    assert get_chat_model(s, model="judge-x").model_name == "judge-x"
    # 裁判未配(judge_model 空串,与 model=None 同语义)→ 回退 llm_model
    assert get_chat_model(s, model=s.judge_model).model_name == s.llm_model
