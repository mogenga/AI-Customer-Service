# tests/test_graph_replies.py
"""固定回复三出口 + log_turn 落库节点单测:三出口各断言事件 dict 逐字段与返回键
(reply_text/messages/turn_messages,投诉另带 suggested_actions),fallback 只补
low_conf 信号帧不落池;log_turn 用 InMemorySessionStore 断言历史收到 turn_messages、
store.append 抛异常时不抛(best-effort)。

fake writer 用 list.append 收集(同 test_graph_retrieval.py:LangGraph 注入的
StreamWriter 本就是单参 callable);三出口话术不掺 LLM,断言即契约。
"""
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from app.graph.nodes.replies import chitchat_reply, complaint_reply, fallback_reply
from app.graph.nodes.turn_log import make_log_turn
from app.graph.prompts import CHITCHAT_REPLY, COMPLAINT_REPLY, FALLBACK_REPLY
from app.services.session_store import InMemorySessionStore


def _config(cid: str = "c-1") -> RunnableConfig:
    return {"configurable": {"thread_id": cid}}


async def test_chitchat_reply_emits_and_returns():
    writer = []
    out = await chitchat_reply({}, writer.append)
    assert writer == [{"type": "reply", "text": CHITCHAT_REPLY, "kind": "chitchat"}]
    assert out == {"reply_text": CHITCHAT_REPLY,
                   "messages": [AIMessage(content=CHITCHAT_REPLY)],
                   "turn_messages": [AIMessage(content=CHITCHAT_REPLY)]}


async def test_complaint_reply_emits_reply_then_actions():
    writer = []
    out = await complaint_reply({}, writer.append)
    assert writer == [{"type": "reply", "text": COMPLAINT_REPLY, "kind": "complaint"},
                      {"type": "actions", "options": ["human", "ticket"], "reason": "complaint"}]
    assert out == {"reply_text": COMPLAINT_REPLY,
                   "messages": [AIMessage(content=COMPLAINT_REPLY)],
                   "turn_messages": [AIMessage(content=COMPLAINT_REPLY)],
                   "suggested_actions": ["human", "ticket"]}


async def test_fallback_reply_emits_reply_and_low_conf_signal():
    writer = []
    out = await fallback_reply({}, _config(cid="c-9"), writer.append)
    assert writer == [{"type": "reply", "text": FALLBACK_REPLY, "kind": "fallback"},
                      {"type": "low_conf", "conversation_id": "c-9",
                       "source": "retrieval_low_conf"}]
    assert out == {"reply_text": FALLBACK_REPLY,
                   "messages": [AIMessage(content=FALLBACK_REPLY)],
                   "turn_messages": [AIMessage(content=FALLBACK_REPLY)]}


async def test_log_turn_persists_turn_messages():
    store = InMemorySessionStore()
    turn = [HumanMessage(content="退货政策是啥"), AIMessage(content="7 天无理由")]
    out = await make_log_turn(store)({"turn_messages": turn}, _config(cid="c-1"))
    assert out == {}
    assert await store.get_history("c-1") == turn


async def test_log_turn_defaults_to_empty_when_no_turn_messages():
    store = InMemorySessionStore()
    await make_log_turn(store)({}, _config(cid="c-2"))
    assert await store.get_history("c-2") == []


async def test_log_turn_survives_store_failure():
    class _BoomStore:
        async def append(self, conversation_id, messages):
            raise RuntimeError("db down")

    out = await make_log_turn(_BoomStore())({"turn_messages": [AIMessage(content="x")]},
                                            _config(cid="c-3"))
    assert out == {}
