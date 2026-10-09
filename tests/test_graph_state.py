# tests/test_graph_state.py
import operator
from typing import get_type_hints

from langgraph.graph.message import add_messages

from app.graph.prompts import (
    AGENT_BUSINESS_SYSTEM_PROMPT,
    AGENT_KNOWLEDGE_SYSTEM_PROMPT,
    VALID_ACTIONS,
)
from app.graph.state import (
    INTENT_ROUTES,
    INTENTS,
    ROUTE_NODES,
    ChatGraphState,
    Toolkit,
)


def test_intent_routes_cover_all_seven():
    assert set(INTENT_ROUTES) == set(INTENTS)
    assert INTENT_ROUTES["商品咨询"] == "knowledge" and INTENT_ROUTES["退款退货"] == "knowledge"
    assert INTENT_ROUTES["物流"] == "business" and INTENT_ROUTES["订单"] == "business" and INTENT_ROUTES["售后"] == "business"
    assert INTENT_ROUTES["投诉"] == "complaint" and INTENT_ROUTES["闲聊"] == "chitchat"


def test_knowledge_prompt_keeps_marker_and_citation_rules():
    assert "【无法回答】" in AGENT_KNOWLEDGE_SYSTEM_PROMPT
    assert "[n]" in AGENT_KNOWLEDGE_SYSTEM_PROMPT
    assert "一般规则" not in AGENT_KNOWLEDGE_SYSTEM_PROMPT   # ch04 禁令不回潮


def test_agent_prompts_declare_suggest_actions_not_create_ticket():
    for p in (AGENT_KNOWLEDGE_SYSTEM_PROMPT, AGENT_BUSINESS_SYSTEM_PROMPT):
        assert "suggest_actions" in p and "create_ticket" not in p


def test_valid_actions_subset():
    assert set(VALID_ACTIONS) == {"human", "ticket"}


def test_intent_prompt_covers_all_seven():
    # 分类 prompt 的枚举与 INTENTS 永不漂移(先例:test_prompt_covers_all_issue_types)
    from app.graph.prompts import INTENT_SYSTEM_PROMPT
    for intent in INTENTS:
        assert intent in INTENT_SYSTEM_PROMPT


def test_route_nodes_mapping():
    assert ROUTE_NODES == {
        "knowledge": "retrieve_knowledge",
        "business": "agent",
        "complaint": "complaint_reply",
        "chitchat": "chitchat_reply",
    }


def test_state_declares_all_keys():
    assert set(ChatGraphState.__annotations__) == {
        "messages", "user_message", "resolved_question", "intent", "route",
        "evidence", "evidence_ok", "evidence_pooled", "reply_text", "agent_steps", "agent_tokens",
        "suggested_actions", "turn_messages",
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
