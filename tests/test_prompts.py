# tests/test_prompts.py
from app.core.config import Settings
from app.graph.prompts import (
    AGENT_AFTER_SALES_SYSTEM_PROMPT,
    AGENT_BUSINESS_SYSTEM_PROMPT,
    AGENT_KNOWLEDGE_SYSTEM_PROMPT,
    INTENT_SYSTEM_PROMPT,
)
from app.prompts.chat import CUSTOMER_SERVICE_SYSTEM_PROMPT
from app.prompts.extraction import build_extraction_prompt
from app.prompts.query_rewrite import QUERY_REWRITE_SYSTEM_PROMPT
from app.tools.catalog import PluginContext
from app.tools.plugins import ticketing

# ch02 旧单一大杂烩 prompt(CUSTOMER_SERVICE_SYSTEM_PROMPT)宣告的五件套工具名;
# ch05 起编排换 LangGraph 图,工具面经 Toolkit 装配(见 app/tools/__init__.py),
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


# ── ch08 Task 10:建单规则 + 工单意图 few-shot + 工具清单口径 ──
# 「一般规则」禁令已由本文件 test_system_prompt_has_citation_and_refusal 与
# test_graph_state 的 knowledge 用例钉住,此处不重复。

def test_all_agent_prompts_have_ticket_rule():
    for p in (AGENT_BUSINESS_SYSTEM_PROMPT, AGENT_KNOWLEDGE_SYSTEM_PROMPT,
              AGENT_AFTER_SALES_SYSTEM_PROMPT):
        assert "create_ticket" in p and "明确要求" in p and "追问" in p


def test_intent_prompt_routes_ticket_requests_to_order():
    assert "帮我建个工单" in INTENT_SYSTEM_PROMPT
    assert INTENT_SYSTEM_PROMPT.count("→ 订单") >= 2   # 工单 few-shot 落订单类


def test_intent_prompt_has_ticket_few_shots():
    # D16 三条逐字钉住:建单/记录诉求归订单,投诉优先仍归投诉
    for line in ("「帮我建个工单,耳机坏了」→ 订单",
                 "「帮我记录一下这个问题」→ 订单",
                 "「我要投诉,顺便建个工单」→ 投诉"):
        assert line in INTENT_SYSTEM_PROMPT


def test_business_prompt_no_hardcoded_tool_name_policy():
    assert "以本轮挂载的工具清单为准" in AGENT_BUSINESS_SYSTEM_PROMPT


def test_chat_prompt_has_ticket_confirmation_rule():
    # 要求 4:旧母本同步建单规则(明确要求 → 追问补齐 → 预览卡确认)
    p = CUSTOMER_SERVICE_SYSTEM_PROMPT
    assert "明确要求" in p and "create_ticket" in p and "追问" in p and "确认" in p


def test_agent_prompts_pin_preview_and_cancel_semantics():
    # 建单规则的结尾两句:预览卡确认(确认)与取消语义(未建单)不得被改丢
    for p in (AGENT_BUSINESS_SYSTEM_PROMPT, AGENT_KNOWLEDGE_SYSTEM_PROMPT,
              AGENT_AFTER_SALES_SYSTEM_PROMPT):
        assert "未建单" in p and "确认" in p


def test_ticket_tool_description_matches_prompt_rule():
    """模型可见的 create_ticket description(ToolSpec.make 取 docstring)必须与新规则同口径:
    禁止「无法处理其诉求」这类授权,缺要素要追问,并写明预览卡确认与取消未建单。"""
    spec = ticketing.build(PluginContext(
        Settings(_env_file=None, llm_base_url="https://api.test/v1",
                 llm_api_key="sk-test", llm_model="test-model"),
        session_factory=object(), conversation_id="7"))[0]
    description = spec.description
    assert "明确要求" in description and "追问" in description
    assert "确认" in description and "未建单" in description
    assert "无法处理其诉求" not in description
    assert "明确要求人工客服" not in description
    # Args 段保留:description / ticket_type 两个参数仍在文档里
    assert "description:" in description and "ticket_type:" in description


def test_prompts_drop_hardcoded_tool_call_verbs():
    # 工具名政策改写后,旧「先调 X」句式不得残留(chat 母本只查订单/物流/商品三句,
    # query_faq 是知识库工具,不在本轮工具清单口径的改写范围内)
    assert "先调" not in AGENT_BUSINESS_SYSTEM_PROMPT
    for p in (AGENT_BUSINESS_SYSTEM_PROMPT, CUSTOMER_SERVICE_SYSTEM_PROMPT):
        for name in ("query_order", "query_logistics", "query_product"):
            assert f"先调 {name}" not in p


def test_after_sales_prompt_guides_after_sales_mcp_tools():
    # D14:售后 prompt 补在保 / 退货进度 MCP 工具的使用指引(工具不在清单时不硬提)
    p = AGENT_AFTER_SALES_SYSTEM_PROMPT
    assert "query_warranty" in p and "query_return_progress" in p
    assert "以工具返回的数据为准" in p
    assert "绝不编造" in p
