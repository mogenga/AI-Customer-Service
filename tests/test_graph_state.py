# tests/test_graph_state.py
import operator
from typing import get_type_hints

from langgraph.graph.message import add_messages

from app.graph.prompts import (
    AFTER_SALES_CANCEL_REPLY,
    AGENT_AFTER_SALES_SYSTEM_PROMPT,
    AGENT_BUSINESS_SYSTEM_PROMPT,
    AGENT_KNOWLEDGE_SYSTEM_PROMPT,
    INTENT_SYSTEM_PROMPT,
    ORDER_NOT_FOUND_REPLY,
    QUERY_EXPAND_SYSTEM_PROMPT,
    RESOLVE_SYSTEM_PROMPT,
    VALID_ACTIONS,
)
from app.graph.state import (
    INTENT_ROUTES,
    INTENTS,
    ROUTE_NODES,
    ChatGraphState,
    Toolkit,
)


def test_intents_cover_all_eight():
    # 第八类「其他」:怪问题/超范围/解析失败的统一兜底(spec §4)
    assert INTENTS == ["商品咨询", "退款退货", "物流", "订单", "售后", "投诉", "闲聊", "其他"]


def test_intent_routes_cover_all_eight():
    assert set(INTENT_ROUTES) == set(INTENTS)
    assert INTENT_ROUTES["商品咨询"] == "knowledge" and INTENT_ROUTES["其他"] == "knowledge"
    assert INTENT_ROUTES["退款退货"] == "after_sales" and INTENT_ROUTES["售后"] == "after_sales"
    assert INTENT_ROUTES["物流"] == "business" and INTENT_ROUTES["订单"] == "business"
    assert INTENT_ROUTES["投诉"] == "complaint" and INTENT_ROUTES["闲聊"] == "chitchat"


def test_route_nodes_mapping():
    assert ROUTE_NODES == {
        "knowledge": "retrieve_knowledge",
        "business": "agent",
        "after_sales": "after_sales_slot",
        "complaint": "complaint_reply",
        "chitchat": "chitchat_reply",
    }


def test_knowledge_prompt_keeps_marker_and_citation_rules():
    assert "【无法回答】" in AGENT_KNOWLEDGE_SYSTEM_PROMPT
    assert "[n]" in AGENT_KNOWLEDGE_SYSTEM_PROMPT
    assert "一般规则" not in AGENT_KNOWLEDGE_SYSTEM_PROMPT   # ch04 禁令不回潮


def test_agent_prompts_expose_create_ticket_and_keep_suggest_actions():
    # ch05 起「绝不自行建单」;ch08 D8 起 create_ticket 挂回 Agent 工具面(唯一写工具),
    # 三路 prompt 同时保留 suggest_actions(投诉/建议转人工的建单出口仍走前端按钮老路)
    for p in (AGENT_KNOWLEDGE_SYSTEM_PROMPT, AGENT_BUSINESS_SYSTEM_PROMPT,
              AGENT_AFTER_SALES_SYSTEM_PROMPT):
        assert "suggest_actions" in p and "create_ticket" in p


def test_valid_actions_include_refund():
    # ch06:售后可退时 Agent 可给出「申请退款」动作
    assert VALID_ACTIONS == ("human", "ticket", "refund")


def test_intent_prompt_covers_all_eight_with_confidence_contract():
    # 分类 prompt 的枚举与 INTENTS 永不漂移(先例:test_prompt_covers_all_issue_types)
    for intent in INTENTS:
        assert intent in INTENT_SYSTEM_PROMPT
    # 强制 JSON 契约:两个字段名逐字出现,置信度区间明示
    assert '"intent"' in INTENT_SYSTEM_PROMPT and '"confidence"' in INTENT_SYSTEM_PROMPT
    assert "0.0" in INTENT_SYSTEM_PROMPT and "1.0" in INTENT_SYSTEM_PROMPT
    assert "其他" in INTENT_SYSTEM_PROMPT   # 拿不准就归「其他」的兜底口径


def test_intent_prompt_has_boundary_few_shots():
    """四条边界 few-shot 必须都在(政策/具体订单、商品咨询/其他、
    投诉/售后、闲聊/其他),逐字钉住示例句防 prompt 漂移。"""
    for example in (
        "退货政策是什么",          # 政策 → 退款退货(范围由售后槽位判定)
        "订单 1001 的耳机能退吗",  # 具体订单 → 同样归退款退货
        "这个耳机续航多久",        # 商品咨询
        "帮我写首诗",              # 其他
        "你们服务太差了",          # 投诉
        "耳机坏了能保修吗",        # 售后(非投诉)
        "今天天气真好",            # 闲聊
        "帮我算一下 17 乘 23",     # 其他(非闲聊)
        # spec §5.2 few-shot 表其余条目(枚举全覆盖,不留空类)
        "我要退了这个订单",        # 退款退货
        "1001 到哪了",             # 物流
        "订单 1001 买的什么",      # 订单
    ):
        assert example in INTENT_SYSTEM_PROMPT


def test_resolve_prompt_contract():
    assert '"resolved_question"' in RESOLVE_SYSTEM_PROMPT
    assert "JSON" in RESOLVE_SYSTEM_PROMPT
    assert "原话" in RESOLVE_SYSTEM_PROMPT        # 已完整 → 逐字复制
    assert "禁止" in RESOLVE_SYSTEM_PROMPT or "不得" in RESOLVE_SYSTEM_PROMPT


def test_query_expand_prompt_contract():
    assert '"queries"' in QUERY_EXPAND_SYSTEM_PROMPT
    assert "JSON" in QUERY_EXPAND_SYSTEM_PROMPT
    # spec §5.3 的六类侧重点
    for focus in ("条件", "时效", "运费", "例外", "流程", "特殊商品"):
        assert focus in QUERY_EXPAND_SYSTEM_PROMPT


def test_after_sales_prompt_contract():
    p = AGENT_AFTER_SALES_SYSTEM_PROMPT
    assert "suggest_actions" in p and "refund" in p     # 可退时给申请退款动作
    assert "【无法回答】" in p                            # 证据不足拒答约定
    assert "不得编造订单数据" in p
    assert "human" in p and "ticket" in p               # 人工/工单出口


def test_after_sales_fixed_replies():
    assert AFTER_SALES_CANCEL_REPLY
    assert ORDER_NOT_FOUND_REPLY.startswith("【无法回答】")


def test_state_declares_all_twenty_four_keys():
    """ch08 起二十四键:ch07 的二十三键(原二十键 + assemble_ctx 产 ctx 三键,整键覆盖、
    无 reducer)+ pending_write_tool_call(写工具确认流暂存,整键覆盖、无 reducer)。"""
    assert set(ChatGraphState.__annotations__) == {
        "messages", "user_message", "resolved_question", "intent", "intent_confidence",
        "route", "evidence", "evidence_ok", "evidence_pooled", "reply_text",
        "agent_steps", "agent_tokens", "suggested_actions", "turn_messages",
        "after_sales_scope", "order_id", "order_data", "order_lookup_ok",
        "expanded_queries", "after_sales_cancelled",
        "ctx_summary", "model_history", "ctx_meta",
        "pending_write_tool_call",
    }


def test_state_reducers_wired():
    hints = get_type_hints(ChatGraphState, include_extras=True)
    assert hints["messages"].__metadata__[0] is add_messages
    assert hints["turn_messages"].__metadata__[0] is operator.add


def test_toolkit_defaults():
    kit = Toolkit()
    assert kit.business_tools == []
    assert kit.query_faq is None
    assert kit.low_conf_sink is None
    assert kit.after_sales_retrieve is None     # ch06 尾部追加,缺省 None
    assert kit.order_options is None
    assert kit.tool_specs is None               # ch08 尾部追加,缺省 None


def test_toolkit_positional_call_stays_compatible():
    # ch05 既有调用形态 Toolkit([], None, None) 不因尾部追加字段而错位
    kit = Toolkit([], None, None)
    assert kit.business_tools == [] and kit.query_faq is None and kit.low_conf_sink is None
    assert kit.after_sales_retrieve is None and kit.order_options is None
