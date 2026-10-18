# tests/test_config.py
import pytest
from pydantic import ValidationError

from app.core.config import Settings


def _base_kwargs(**over):
    kw = {
        "_env_file": None,  # 屏蔽 .env:保证单测封闭,Task 10 之后仓库里存在 .env 也不会串味
        "llm_base_url": "https://api.deepseek.com",
        "llm_api_key": "sk-test",
        "llm_model": "deepseek-chat",
        "llm_temperature": 0.7,  # 钉死:_env_file=None 不挡 os.environ,环境变量会盖掉字段默认值
        "history_token_budget": 3000,  # 同上
    }
    kw.update(over)
    return kw


def test_defaults():
    s = Settings(**_base_kwargs())
    assert s.history_token_budget == 3000
    assert s.llm_temperature == 0.7


def test_required_fields_missing_raises(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)  # 防环境变量泄漏
    with pytest.raises(ValidationError):
        Settings(llm_base_url="https://x", llm_api_key="k", _env_file=None)  # 屏蔽 .env 后确实缺 llm_model


def test_overrides():
    s = Settings(**_base_kwargs(history_token_budget=100, llm_temperature=0.2))
    assert s.history_token_budget == 100
    assert s.llm_temperature == 0.2


def test_get_settings_reads_env_and_caches(monkeypatch, tmp_path):
    import app.core.config as cfg

    monkeypatch.chdir(tmp_path)  # .env 是相对 CWD 的相对路径,chdir 后畸形 .env 自然读不到
    monkeypatch.setenv("LLM_BASE_URL", "https://api.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-env")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    cfg.get_settings.cache_clear()
    s1 = cfg.get_settings()
    s2 = cfg.get_settings()
    assert s1 is s2
    assert s1.llm_model == "test-model"
    cfg.get_settings.cache_clear()  # 清理缓存,避免污染其他测试


def test_db_url_defaults():
    s = Settings(**_base_kwargs())
    assert s.db_host == "127.0.0.1"
    assert s.db_port == 3307
    assert s.db_name == "ai_customer_service"
    # db_url 是 sqlalchemy URL 对象(URL.create 构造,防密码特殊字符),断言取渲染串
    assert s.db_url.render_as_string(hide_password=False) == (
        "mysql+asyncmy://root:cs_root_2026@127.0.0.1:3307/ai_customer_service?charset=utf8mb4"
    )


def test_db_url_driver_fallback():
    s = Settings(**_base_kwargs(db_driver="aiomysql", db_password="p"))
    assert s.db_url.render_as_string(hide_password=False).startswith("mysql+aiomysql://root:p@")


def test_ch03_settings_defaults():
    s = Settings(**_base_kwargs())
    # 11 个 ch03 字段全断言,顺序对齐 config.py 字段定义
    assert s.embed_base_url == "https://api.siliconflow.cn/v1"
    assert s.embed_api_key == ""
    assert s.embed_model == "BAAI/bge-m3"
    assert s.embed_dim == 1024
    assert s.milvus_uri == "http://127.0.0.1:19530"
    assert s.milvus_collection == "knowledge"
    assert s.chunk_max_chars == 500
    assert s.chunk_overlap_chars == 80
    assert s.embed_batch_size == 64
    assert s.faq_top_k == 10
    assert s.mine_batch_sessions == 20


def test_ch04_settings_defaults():
    s = Settings(**_base_kwargs())
    assert s.rerank_model == "BAAI/bge-reranker-v2-m3"
    assert s.rerank_refusal_threshold == 0.11
    assert s.judge_model == ""
    assert s.hybrid_candidates == 50
    assert s.faq_top_k == 10


def test_ch06_settings_defaults():
    """ch06 分流器四配置:小模型缺省空(只用大模型)、升级阈值 0.6、
    扩写上限 4 条、预处理(消解/意图)单次超时 15 秒。"""
    s = Settings(**_base_kwargs())
    assert s.intent_small_model == ""
    assert s.intent_escalation_threshold == 0.6
    assert s.after_sales_max_queries == 4
    assert s.preprocess_timeout_seconds == 15.0


def test_ch06_settings_overrides():
    s = Settings(**_base_kwargs(intent_small_model="qwen-turbo",
                                intent_escalation_threshold=0.75,
                                after_sales_max_queries=3,
                                preprocess_timeout_seconds=5.0))
    assert s.intent_small_model == "qwen-turbo"
    assert s.intent_escalation_threshold == 0.75
    assert s.after_sales_max_queries == 3
    assert s.preprocess_timeout_seconds == 5.0
