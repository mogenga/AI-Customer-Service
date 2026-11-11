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
    }
    kw.update(over)
    return kw


def test_defaults():
    s = Settings(**_base_kwargs())
    assert s.llm_temperature == 0.7


def test_required_fields_missing_raises(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)  # 防环境变量泄漏
    with pytest.raises(ValidationError):
        Settings(llm_base_url="https://x", llm_api_key="k", _env_file=None)  # 屏蔽 .env 后确实缺 llm_model


def test_overrides():
    s = Settings(**_base_kwargs(llm_temperature=0.2))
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


def test_rewrite_timeout_default_and_env_example():
    """改写 LLM 独立超时:默认 8.0s(远小于 faq_tool_timeout_seconds 20s),
    且 .env.example 记录该键(运维照样例敲得对)。"""
    from pathlib import Path

    assert Settings(**_base_kwargs()).rewrite_timeout_seconds == 8.0
    text = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    assert "REWRITE_TIMEOUT_SECONDS" in text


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


def test_agent_max_steps_accepts_both_env_names(monkeypatch):
    """环境变量两名并存:ch07 验收命令按 brief 原文写 MAX_AGENT_STEPS=3,
    字段名派生的 AGENT_MAX_STEPS 同为合法名;缺省仍 5。

    修复前只有 AGENT_MAX_STEPS 生效,MAX_AGENT_STEPS 被静默忽略,
    演示预算静默变成 3250/2275/975(而非 5650/3954/1695)。"""
    monkeypatch.delenv("AGENT_MAX_STEPS", raising=False)
    monkeypatch.delenv("MAX_AGENT_STEPS", raising=False)
    assert Settings(**_base_kwargs()).agent_max_steps == 5

    monkeypatch.setenv("MAX_AGENT_STEPS", "3")
    assert Settings(**_base_kwargs()).agent_max_steps == 3

    monkeypatch.delenv("MAX_AGENT_STEPS")
    monkeypatch.setenv("AGENT_MAX_STEPS", "4")
    assert Settings(**_base_kwargs()).agent_max_steps == 4


def test_rerank_top_k_rejects_non_positive():
    """rerank_top_k 至少 1(终审 Minor):0 会让证据截取静默丢掉全部检索结果,
    K=0 是配置错误不是「不截」开关。"""
    assert Settings(**_base_kwargs()).rerank_top_k == 5
    assert Settings(**_base_kwargs(rerank_top_k=1)).rerank_top_k == 1
    with pytest.raises(ValidationError):
        Settings(**_base_kwargs(rerank_top_k=0))


def test_env_example_documents_ch07_knobs():
    """I3 回归(终审):.env.example 与 Settings 同步——ch07 有实际取值/意义的字段都要在
    样例里出现(可注释形式),退役的 HISTORY_TOKEN_BUDGET 不得残留。

    这是轻量守卫(只查键名在场),不做 .env.example ↔ .env 的逐行镜像——样例文件允许
    注释掉的可调旋钮,只保证「运维照样例敲名字敲得对」。"""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    for key in ("LOG_FILE", "MODEL_CONTEXT_WINDOW", "MAX_OUTPUT_TOKENS",
                "MAX_USER_INPUT_TOKENS", "MAX_AGENT_STEPS", "TOOL_RESULT_MAX_TOKENS",
                "RERANK_TOP_K", "SUMMARY_TIMEOUT_SECONDS"):
        assert key in text, f".env.example 缺 ch07 键 {key}"
    assert "HISTORY_TOKEN_BUDGET" not in text, "退役键 HISTORY_TOKEN_BUDGET 不应留在样例里"


def test_ch07_budget_defaults():
    """ch07 上下文预算十二键:全部带默认值,后续任务(预算公式/分层/摘要/日志)按名消费。

    默认窗口 65536(D7:验收 3 靠它,验收 2 用 env 显式压到 18000);各项预留之和
    从窗口倒推 history_budget。超时 60.0 与 llm.py 客户端层 60s 双保险;log_file
    空 = 仅 stdout(单测不写文件)。
    """
    s = Settings(**_base_kwargs())
    assert s.model_context_window == 65536
    assert s.max_output_tokens == 2000
    assert s.max_user_input_tokens == 2000
    assert s.tool_result_max_tokens == 1200
    assert s.rerank_top_k == 5
    assert s.layer1_ratio == 0.7
    assert s.system_reserve_tokens == 900
    assert s.evidence_item_reserve_tokens == 230
    assert s.summary_reserve_tokens == 900
    assert s.safety_margin_tokens == 1800
    assert s.summary_timeout_seconds == 60.0
    assert s.log_file == ""


def test_ch08_mcp_defaults():
    s = Settings(**_base_kwargs())  # 该文件既有封闭构造 helper
    assert s.mcp_logistics_url == "http://127.0.0.1:8765/mcp"
    assert s.mcp_after_sales_url == "http://127.0.0.1:8766/mcp"
    assert s.mcp_tool_list_timeout_seconds == 5.0
    assert s.mcp_call_timeout_seconds == 10.0
