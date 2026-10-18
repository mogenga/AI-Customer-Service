# tests/test_graph_preprocess.py
"""预处理节点单测:resolve_ctx 透传与 LLM 指代消解、classify_intent 容错解析与兜底、
route_by_intent 路由表。

fake LLM 用 RunnableLambda 返回固定文本(先例:make_query_faq 集成测试的 rewriter 注入形态)
——这里钉死的是解析/兜底/路由语义,不掺真 LLM 的随机性;真模型接线由装配任务验。
"""
import asyncio
import time

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda

from app.graph.nodes.preprocess import (
    make_classify_intent,
    make_resolve_ctx,
    resolve_ctx,
    route_by_intent,
)


async def test_resolve_ctx_passes_through_user_message():
    # 缺省透传形态(无 LLM):resolved_question 原样取 user_message,本轮消息进 turn_messages
    out = await resolve_ctx({"user_message": "这个多少钱", "messages": []})
    assert out == {
        "resolved_question": "这个多少钱",
        "turn_messages": [HumanMessage("这个多少钱")],
    }


async def test_resolve_ctx_uses_llm_rewrite():
    fake = RunnableLambda(lambda _: '{"resolved_question": "订单 1001 的耳机能退吗"}')
    out = await make_resolve_ctx(fake, timeout=1.0)({"user_message": "它能退吗", "messages": [HumanMessage("订单 1001 买的耳机")]})
    assert out["resolved_question"] == "订单 1001 的耳机能退吗"
    assert out["turn_messages"] == [HumanMessage("它能退吗")]


async def test_resolve_ctx_passthrough_when_complete():
    fake = RunnableLambda(lambda _: '{"resolved_question": "退货政策是什么"}')
    out = await make_resolve_ctx(fake, timeout=1.0)({"user_message": "退货政策是什么", "messages": []})
    assert out["resolved_question"] == "退货政策是什么"


async def test_resolve_ctx_falls_back_on_garbage_and_error():
    for fake in (RunnableLambda(lambda _: "没有 JSON"), RunnableLambda(lambda _: '{"resolved_question": ""}')):
        out = await make_resolve_ctx(fake, timeout=1.0)({"user_message": "它能退吗", "messages": []})
        assert out["resolved_question"] == "它能退吗"
    async def boom(_): raise RuntimeError("down")
    out = await make_resolve_ctx(RunnableLambda(boom), timeout=1.0)({"user_message": "它能退吗", "messages": []})
    assert out["resolved_question"] == "它能退吗"


async def test_resolve_ctx_times_out_fast():
    async def slow(_):
        await asyncio.sleep(0.5)
        return '{"resolved_question": "x"}'
    started = time.monotonic()
    out = await make_resolve_ctx(RunnableLambda(slow), timeout=0.05)({"user_message": "原话", "messages": []})
    assert out["resolved_question"] == "原话"
    assert time.monotonic() - started < 0.3


async def test_classify_parses_intent_and_route():
    fake = RunnableLambda(lambda _: '{"intent": "投诉", "reason": "用户不满"}')
    node = make_classify_intent(fake)
    out = await node({"user_message": "我要投诉", "messages": []})
    assert out == {"intent": "投诉", "route": "complaint"}


async def test_classify_falls_back_on_garbage():
    fake = RunnableLambda(lambda _: '抱歉我不明白')       # 非 JSON
    out = await make_classify_intent(fake)({"user_message": "退款", "messages": []})
    assert out == {"intent": "商品咨询", "route": "knowledge"}


async def test_classify_falls_back_on_unknown_intent():
    fake = RunnableLambda(lambda _: '{"intent": "聊天天"}')  # 超出七类
    out = await make_classify_intent(fake)({"user_message": "嗨", "messages": []})
    assert out["intent"] == "商品咨询"


async def test_classify_falls_back_on_llm_error():
    async def boom(_): raise RuntimeError("upstream down")
    out = await make_classify_intent(RunnableLambda(boom))({"user_message": "查订单", "messages": []})
    assert out == {"intent": "商品咨询", "route": "knowledge"}   # 兜底不抛,走最安全的知识路


def test_route_by_intent_maps_to_nodes():
    assert route_by_intent({"route": "knowledge"}) == "retrieve_knowledge"
    assert route_by_intent({"route": "business"}) == "agent"
    assert route_by_intent({"route": "complaint"}) == "complaint_reply"
    assert route_by_intent({"route": "chitchat"}) == "chitchat_reply"
    assert route_by_intent({}) == "retrieve_knowledge"      # 缺路由兜底知识路
