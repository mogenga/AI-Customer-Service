# tests/test_chat_service_tools.py
"""单轮编排:事件序列、二次调用不绑工具、回灌与落库、失败兜底。"""
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from app.prompts.chat import CUSTOMER_SERVICE_SYSTEM_PROMPT
from app.services.chat_service import ChatService
from app.services.session_store import InMemorySessionStore
from tests.fakes import ScriptedChatModel

TOOL_CALL = {"id": "call_1", "name": "fake_query", "args": {"query": "订单 1001"}}


@tool
async def fake_query(query: str) -> str:
    """假查询。Args: query: 任意词"""
    return "查询结果:顺丰已发货"


async def _drain(service, cid, msg):
    return [ev async for ev in service.stream_reply(cid, msg)]


async def test_tool_path_event_order_and_convergence():
    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[TOOL_CALL]),
        AIMessage(content="您的订单已由顺丰发出"),
    ])
    store = InMemorySessionStore()
    service = ChatService(store=store, llm=model, token_budget=3000,
                          tools_builder=lambda cid, user_message=None: [fake_query])
    cid = await service.ensure_conversation(None, "guest")
    events = await _drain(service, cid, "订单 1001 到哪了")

    assert events == [
        {"type": "tool", "name": "fake_query", "status": "running"},
        {"type": "tool", "name": "fake_query", "status": "done", "ok": True},
        {"type": "delta", "content": "您的订单已由顺丰发出"},
    ]
    assert model.binds == [[fake_query]]               # 只绑了一次(第二次调用不绑工具)
    # 第二次调用(最后一次 astream)的输入包含 assistant 申请单与 ToolMessage
    second_call_msgs = model.seen[-1]
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "call_1" for m in second_call_msgs)
    assert any(isinstance(m, AIMessage) and m.tool_calls for m in second_call_msgs)
    # 落库:完整四件套
    history = await store.get_history(cid)
    assert [type(m) for m in history] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    # tool_calls 落库还原后带 langchain 补的 "type" 键,按业务三元组比较
    assert [(tc["id"], tc["name"]) for tc in history[1].tool_calls] == [("call_1", "fake_query")]


async def test_no_tool_path_streams_deltas():
    model2 = ScriptedChatModel(scripted=[AIMessage(content="您好呀")])
    store = InMemorySessionStore()
    service = ChatService(store=store, llm=model2, token_budget=3000,
                          tools_builder=lambda cid, user_message=None: [fake_query])
    cid = await service.ensure_conversation(None, "guest")
    events = await _drain(service, cid, "在吗")
    assert events == [{"type": "delta", "content": "您好呀"}]
    history = await store.get_history(cid)
    assert [type(m) for m in history] == [HumanMessage, AIMessage]
    assert history[1].tool_calls == []


async def test_tool_failure_degrades_to_error_tool_message():
    @tool
    async def broken(query: str) -> str:
        """必炸。Args: query: 任意词"""
        raise RuntimeError("down")

    model = ScriptedChatModel(scripted=[
        # 注意用 broken 的名字申请,别复用模块级 TOOL_CALL(fake_query)——否则走 unknown_tool 分支,测不到重试耗尽
        AIMessage(content="", tool_calls=[{"id": "call_1", "name": "broken", "args": {"query": "查一下"}}]),
        AIMessage(content="查询出了点问题,请您稍后再试"),
    ])
    store = InMemorySessionStore()
    service = ChatService(store=store, llm=model, token_budget=3000,
                          tools_builder=lambda cid, user_message=None: [broken],
                          tool_max_retries=1, tool_retry_delay_seconds=0.0)
    cid = await service.ensure_conversation(None, "guest")
    events = await _drain(service, cid, "查一下")
    assert events[1]["ok"] is False
    history = await store.get_history(cid)
    err = json.loads(history[2].content)
    assert err["error"] == "tool_failed"


async def test_disconnect_mid_tool_loop_repairs_orphan():
    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[TOOL_CALL]),
        AIMessage(content="不该出现"),
    ])
    store = InMemorySessionStore()
    service = ChatService(store=store, llm=model, token_budget=3000,
                          tools_builder=lambda cid, user_message=None: [fake_query])
    cid = await service.ensure_conversation(None, "guest")
    gen = service.stream_reply(cid, "查一下")
    assert await gen.__anext__() == {"type": "tool", "name": "fake_query", "status": "running"}
    await gen.aclose()
    history = await store.get_history(cid)
    assert [type(m) for m in history] == [HumanMessage, AIMessage, ToolMessage]
    assert history[2].tool_call_id == "call_1"
    assert json.loads(history[2].content)["error"] == "cancelled"


async def test_tool_path_with_leading_text_keeps_content_in_assistant():
    model = ScriptedChatModel(scripted=[
        AIMessage(content="我先查一下", tool_calls=[TOOL_CALL]),
        AIMessage(content="查到了,顺丰已发货"),
    ])
    store = InMemorySessionStore()
    service = ChatService(store=store, llm=model, token_budget=3000,
                          tools_builder=lambda cid, user_message=None: [fake_query])
    cid = await service.ensure_conversation(None, "guest")
    events = await _drain(service, cid, "订单 1001 到哪了")
    assert events == [
        {"type": "delta", "content": "我先查一下"},
        {"type": "tool", "name": "fake_query", "status": "running"},
        {"type": "tool", "name": "fake_query", "status": "done", "ok": True},
        {"type": "delta", "content": "查到了,顺丰已发货"},
    ]
    history = await store.get_history(cid)
    assert [type(m) for m in history] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    assert history[1].content == "我先查一下"       # 正文与申请单同条落库,不另起 AIMessage
    assert [(tc["id"], tc["name"]) for tc in history[1].tool_calls] == [("call_1", "fake_query")]


async def test_history_included_in_first_call():
    model = ScriptedChatModel(scripted=[AIMessage(content="收到")])
    store = InMemorySessionStore()
    service = ChatService(store=store, llm=model, token_budget=3000,
                          tools_builder=lambda cid, user_message=None: [])
    cid = await service.ensure_conversation(None, "guest")
    await store.append(cid, [HumanMessage(content="上一轮")])
    await _drain(service, cid, "新问题")
    first_call_msgs = model.seen[0]
    assert first_call_msgs[0].content == CUSTOMER_SERVICE_SYSTEM_PROMPT
    assert any(isinstance(m, HumanMessage) and m.content == "上一轮" for m in first_call_msgs)
