# tests/test_prompts.py
from app.prompts.chat import CUSTOMER_SERVICE_SYSTEM_PROMPT
from app.prompts.extraction import build_extraction_prompt
from app.prompts.query_rewrite import QUERY_REWRITE_SYSTEM_PROMPT

# ch02 旧单一大杂烩 prompt(CUSTOMER_SERVICE_SYSTEM_PROMPT)宣告的五件套工具名;
# ch05 起编排换 LangGraph 图,工具面经 Toolkit 装配(见 app/tools/make_toolkit_builder),
# 本文件只钉旧 prompt 常量自身与其宣告的工具名不漂移
TOOL_NAMES = ("query_order", "query_product", "query_logistics", "query_faq", "create_ticket")


def test_chat_prompt_constant_exists():
    assert isinstance(CUSTOMER_SERVICE_SYSTEM_PROMPT, str)
    assert "电商智能客服助手" in CUSTOMER_SERVICE_SYSTEM_PROMPT


def test_chat_prompt_mentions_all_five_tools():
    for name in TOOL_NAMES:
        assert name in CUSTOMER_SERVICE_SYSTEM_PROMPT


def test_chat_prompt_forbids_fabrication_and_drops_pre_tool_wording():
    assert "严禁编造" in CUSTOMER_SERVICE_SYSTEM_PROMPT
    # ch01 无工具时代的旧表述:ch02 有工具后必须删,否则模型不敢调 query_order
    assert "你无法查询实时订单" not in CUSTOMER_SERVICE_SYSTEM_PROMPT


def test_system_prompt_has_citation_and_refusal():
    # ch04:引用角标 + 自评拒答标记逐字一致(线上按 startswith("【无法回答】") 检测,
    # ch05 起检测点在图 agent 节点)
    p = CUSTOMER_SERVICE_SYSTEM_PROMPT
    assert "[n]" in p and "【无法回答】" in p
    assert "一般规则" not in p                 # ch03 兜底条款必须删干净
    assert "不承诺" in p or "禁止承诺" in p    # 负面知识清单
    assert "到账" in p                         # 具体负面项点名到账时间


def test_query_rewrite_prompt_constant_exists():
    # ch04 改写 prompt 与产出 JSON 键名永不漂移(解析侧按 normalized/synonyms 取值)
    assert isinstance(QUERY_REWRITE_SYSTEM_PROMPT, str)
    for key in ("normalized", "synonyms", "JSON"):
        assert key in QUERY_REWRITE_SYSTEM_PROMPT


def test_extraction_prompt_formats_without_placeholder_error():
    prompt = build_extraction_prompt()
    out = prompt.invoke({"text": "我要退款"}).to_messages()
    assert len(out) == 1
    assert "我要退款" in out[0].content
    assert "退款、退货退款、换货" in out[0].content  # 枚举值在模板里


def test_prompt_covers_all_issue_types():
    from app.services.schemas import IssueType
    prompt = build_extraction_prompt()
    out = prompt.invoke({"text": "x"}).to_messages()[0].content
    for member in IssueType:
        assert member.value in out  # 枚举值与模板永不漂移


def test_extraction_prompt_has_no_brace_residue():
    prompt = build_extraction_prompt()
    out = prompt.invoke({"text": "我要退款"}).to_messages()
    assert "{{" not in out[0].content and "}}" not in out[0].content
