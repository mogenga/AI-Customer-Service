# tests/test_chat_service.py
import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from app.services.chat_service import ChatService
from app.services.session_store import InMemorySessionStore
from app.tools.knowledge import _HINT_GATE, _HINT_MISS
from tests.fakes import ScriptedChatModel


@pytest.fixture
def store():
    return InMemorySessionStore()


async def _collect(service: ChatService, cid: str, message: str):
    return [ev async for ev in service.stream_reply(cid, message)]


async def test_stream_yields_deltas_and_saves_history(store):
    model = ScriptedChatModel(pieces=["您好", "\n", "在的呢"])
    service = ChatService(store=store, llm=model, token_budget=3000)
    events = await _collect(service, "c1", "你好")
    assert events == [
        {"type": "delta", "content": "您好"},
        {"type": "delta", "content": "\n"},
        {"type": "delta", "content": "在的呢"},
    ]
    history = await store.get_history("c1")
    assert [type(m) for m in history] == [HumanMessage, AIMessage]
    assert history[1].content == "您好\n在的呢"  # 完整回复落历史


async def test_second_round_receives_history(store):
    model = ScriptedChatModel(pieces=["首", "复"])
    service = ChatService(store=store, llm=model, token_budget=3000)
    await _collect(service, "c1", "第一问")

    seen: dict = {}

    class SpyModel(ScriptedChatModel):
        # 注意:服务走 astream,必须覆写 _astream 才能捕获输入(覆写 _generate 不会被调用)
        async def _astream(self, messages, **kwargs):
            seen["messages"] = list(messages)
            async for c in super()._astream(messages, **kwargs):
                yield c

    spy = SpyModel(pieces=["二", "复"])
    service2 = ChatService(store=store, llm=spy, token_budget=3000)
    await _collect(service2, "c1", "第二问")
    contents = [m.content for m in seen["messages"]]
    assert "第一问" in contents and "首复" in contents  # 历史(含上轮回复)被注入
    assert seen["messages"][-1].content == "第二问"  # 当前输入在最后
    assert contents.count("第二问") == 1  # 当前输入只经 {input} 注入一次,不得混入 history


async def test_midstream_error_saves_partial_reply(store):
    model = ScriptedChatModel(pieces=["部分", "\n", "爆"], fail_at=2)
    service = ChatService(store=store, llm=model, token_budget=3000)
    with pytest.raises(RuntimeError):
        await _collect(service, "c1", "你好")
    history = await store.get_history("c1")
    assert [m.content for m in history] == ["你好", "部分\n"]  # 部分回复也落历史


async def test_client_disconnect_saves_partial_reply(store):
    service = ChatService(store=store, llm=ScriptedChatModel(pieces=["一", "二"]), token_budget=3000)
    agen = service.stream_reply("c1", "你好")
    assert await agen.__anext__() == {"type": "delta", "content": "一"}
    await agen.aclose()  # 模拟客户端断开 → GeneratorExit
    assert [m.content for m in await store.get_history("c1")] == ["你好", "一"]


async def test_upstream_down_saves_user_message_only(store):
    model = ScriptedChatModel(pieces=["x"], fail_at=0)
    service = ChatService(store=store, llm=model, token_budget=3000)
    with pytest.raises(RuntimeError):
        await _collect(service, "c1", "你好")
    assert [m.content for m in await store.get_history("c1")] == ["你好"]


async def test_budget_trims_history_before_invoke(store):
    # 造一条很长很旧的历史
    await store.append("c1", [HumanMessage(content="老" * 500), AIMessage(content="旧" * 500)])
    seen: dict = {}

    class SpyModel(ScriptedChatModel):
        async def _astream(self, messages, **kwargs):  # 捕获流式路径的输入
            seen["messages"] = list(messages)
            async for c in super()._astream(messages, **kwargs):
                yield c

    service = ChatService(store=store, llm=SpyModel(pieces=["ok"]), token_budget=1)
    await _collect(service, "c1", "新问题")
    contents = [m.content for m in seen["messages"]]
    assert ("老" * 500) not in contents  # 超预算旧消息被裁掉
    assert ("旧" * 500) in contents  # 保底条被保留(正向断言,防 floor 回归)
    assert contents[-1] == "新问题"


# ── ch04 T10:sources 事件 + 自评闸落池 + per-tool 超时透传 ──

# 与 query_faq v2 出参同构(items 原样转发,不二次加工)
FAQ_RESULTS = [
    {"n": 1, "chunk_id": 11, "section_path": "退货政策/邮费", "question": "邮费是多少?",
     "answer": "满 99 元包邮", "category": "退货政策", "score": 0.9},
]

FAQ_CALL = {"id": "call_1", "name": "query_faq", "args": {"keyword": "邮费多少"}}

REFUSAL = "【无法回答】暂无对应知识,已记录您的反馈"


def _fake_query_faq(results: list[dict], hint: str = _HINT_GATE):
    """名字必须是 query_faq:ChatService 的 sources/low_conf 分支按工具名识别(分支触发的前提)。
    空 results 的 hint 缺省是检索闸文案(_HINT_GATE,与 app/tools/knowledge.py 逐字同源);
    空关键词路径(_HINT_MISS)由调用方显式传入,以区分「未检索」与「检索了但不可答」。"""

    @tool
    async def query_faq(keyword: str, category: str = "") -> str:
        """假 FAQ 检索。Args: keyword: 任意词;category: 类目"""
        if results:
            return json.dumps({"results": results}, ensure_ascii=False)
        return json.dumps({"results": [], "hint": hint}, ensure_ascii=False)

    return query_faq


query_faq_hit = _fake_query_faq(FAQ_RESULTS)
query_faq_miss = _fake_query_faq([])                                  # 检索闸(零召回/低分,已落池)
query_faq_empty_kw = _fake_query_faq([], hint=_HINT_MISS)             # 空关键词(未检索、不落池)


class FakeSink:
    """make_low_conf_sink 产物同签名 (raw_question, source, reason, conversation_id,
    *, original_question=None);只记录。"""

    def __init__(self):
        self.calls = []

    async def __call__(self, raw_question, source, reason, conversation_id=None,
                       *, original_question=None):
        self.calls.append({"raw_question": raw_question, "source": source,
                           "reason": reason, "conversation_id": conversation_id,
                           "original_question": original_question})


def _tool_service(model, store, tools, **kw) -> ChatService:
    return ChatService(store=store, llm=model, token_budget=3000,
                       tools_builder=lambda cid, user_message=None: tools, **kw)


async def test_sources_event_emitted_after_tool_done(store):
    """第一调用带 query_faq tool_call,工具结果 JSON 含 results →
    事件序 tool(running) → tool(done) → sources(items=results) → delta*;
    items 是工具结果 JSON 里 results 的原样转发,conversation_id 随帧带出。"""
    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[FAQ_CALL]),
        AIMessage(content="满 99 元包邮 [1]"),
    ])
    service = _tool_service(model, store, [query_faq_hit])
    cid = await service.ensure_conversation(None, "guest")
    events = await _collect(service, cid, "邮费多少")
    assert events == [
        {"type": "tool", "name": "query_faq", "status": "running"},
        {"type": "tool", "name": "query_faq", "status": "done", "ok": True},
        {"type": "sources", "conversation_id": cid, "items": FAQ_RESULTS},
        {"type": "delta", "content": "满 99 元包邮 [1]"},
    ]


async def test_sources_absent_on_miss(store):
    """工具结果 results=[](检索闸拒答)→ 无 sources 事件,流照常收敛;
    G3 起闸拒答改发 low_conf(见下),sources 仍只在命中时出现。"""
    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[FAQ_CALL]),
        AIMessage(content=REFUSAL),
    ])
    service = _tool_service(model, store, [query_faq_miss])
    cid = await service.ensure_conversation(None, "guest")
    events = await _collect(service, cid, "外星商品怎么退")
    assert [e["type"] for e in events] == ["tool", "tool", "low_conf", "delta"]
    assert events[1] == {"type": "tool", "name": "query_faq", "status": "done", "ok": True}


# ── ch04 G3:检索闸 low_conf 事件(池已记录 ↔ 前端轻提示一致化)──

async def test_low_conf_event_on_gate_hint(store):
    """检索闸 hint(与 app/tools/knowledge.py 的 _HINT_GATE 逐字同源)→ 工具 done 后
    补发 low_conf 事件(source=retrieval_low_conf、conversation_id 随帧带出);
    results=[] 无 sources,low_conf 是前端「已入池」提示的唯一触发源。"""
    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[FAQ_CALL]),
        AIMessage(content="这个问题我暂时答不了,已帮您记录。"),   # 自然语言婉拒,无 marker
    ])
    service = _tool_service(model, store, [query_faq_miss])
    cid = await service.ensure_conversation(None, "guest")
    events = await _collect(service, cid, "外星商品怎么退")
    assert events == [
        {"type": "tool", "name": "query_faq", "status": "running"},
        {"type": "tool", "name": "query_faq", "status": "done", "ok": True},
        {"type": "low_conf", "conversation_id": cid, "source": "retrieval_low_conf"},
        {"type": "delta", "content": "这个问题我暂时答不了,已帮您记录。"},
    ]


async def test_low_conf_absent_on_empty_keyword_hint(store):
    """空关键词 _HINT_MISS(未检索、不落池)→ 不发 low_conf;两 hint 逐字区分。"""
    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[FAQ_CALL]),
        AIMessage(content="请问您具体想问什么?"),
    ])
    service = _tool_service(model, store, [query_faq_empty_kw])
    cid = await service.ensure_conversation(None, "guest")
    events = await _collect(service, cid, "在吗")
    assert [e["type"] for e in events] == ["tool", "tool", "delta"]


async def test_low_conf_absent_on_hit(store):
    """results 非空(命中)→ 只有 sources、无 low_conf;命中路径不产提示。"""
    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[FAQ_CALL]),
        AIMessage(content="满 99 元包邮 [1]"),
    ])
    service = _tool_service(model, store, [query_faq_hit])
    cid = await service.ensure_conversation(None, "guest")
    events = await _collect(service, cid, "邮费多少")
    assert [e["type"] for e in events] == ["tool", "tool", "sources", "delta"]
    assert events[2] == {"type": "sources", "conversation_id": cid, "items": FAQ_RESULTS}


async def test_low_conf_absent_on_tool_failure(store):
    """工具失败(ok=False)→ 不产 low_conf/sources:失败兜底不是「闸拒答」,前端不该提示入池。"""

    @tool
    async def query_faq(keyword: str, category: str = "") -> str:
        """必炸的假检索(名字必须是 query_faq)。
        Args: keyword: 任意词;category: 类目"""
        raise RuntimeError("down")

    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[FAQ_CALL]),
        AIMessage(content="查询出了点问题,请您稍后再试"),
    ])
    service = _tool_service(model, store, [query_faq],
                            tool_max_retries=1, tool_retry_delay_seconds=0.0)
    cid = await service.ensure_conversation(None, "guest")
    events = await _collect(service, cid, "外星商品怎么退")
    assert [e["type"] for e in events] == ["tool", "tool", "delta"]
    assert events[1]["ok"] is False


async def test_self_check_gate_pools_on_marker(store):
    """第二次调用输出以「【无法回答】」开头 → sink(message, "self_check", 拒答文本摘录,
    conversation_id) 被调;拒答文本照常走 delta(用户可见,不截断流)。"""
    sink = FakeSink()
    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[FAQ_CALL]),
        AIMessage(content=REFUSAL),
    ])
    service = _tool_service(model, store, [query_faq_miss], low_conf_sink=sink)
    cid = await service.ensure_conversation(None, "guest")
    events = await _collect(service, cid, "外星商品怎么退")
    assert "".join(e["content"] for e in events if e["type"] == "delta") == REFUSAL
    assert sink.calls == [{
        "raw_question": "外星商品怎么退", "source": "self_check",
        "reason": REFUSAL[:200], "conversation_id": cid,
        "original_question": "外星商品怎么退",   # G4:自评闸同步带原话
    }]


async def test_no_sink_no_crash(store):
    """low_conf_sink=None(ch01 形态)→ 标记检测跳过,不炸;拒答文本照常流出。"""
    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[FAQ_CALL]),
        AIMessage(content=REFUSAL),
    ])
    service = _tool_service(model, store, [query_faq_miss])  # low_conf_sink 缺省 None
    cid = await service.ensure_conversation(None, "guest")
    events = await _collect(service, cid, "外星商品怎么退")
    assert "".join(e["content"] for e in events if e["type"] == "delta") == REFUSAL


async def test_self_check_gate_only_on_marker(store):
    """正常回答(无拒答标记)不落池——闸只在「【无法回答】」开头时触发,不把每轮对话都当拒答。"""
    sink = FakeSink()
    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[FAQ_CALL]),
        AIMessage(content="满 99 元包邮 [1]"),
    ])
    service = _tool_service(model, store, [query_faq_hit], low_conf_sink=sink)
    cid = await service.ensure_conversation(None, "guest")
    await _collect(service, cid, "邮费多少")
    assert sink.calls == []


async def test_self_check_gate_on_no_tool_reply(store):
    """无工具早退路径同款落池(T10 收口裁决):模型对商品咨询可能不调 query_faq
    直接回答——首答以「【无法回答】」开头 → sink 被调(self_check)+ 文本照常 delta。"""
    sink = FakeSink()
    model = ScriptedChatModel(pieces=[REFUSAL])   # 无 tool_calls → 走早退路径
    service = _tool_service(model, store, [query_faq_hit], low_conf_sink=sink)
    cid = await service.ensure_conversation(None, "guest")
    events = await _collect(service, cid, "你们卖手机吗")
    assert "".join(e["content"] for e in events if e["type"] == "delta") == REFUSAL
    assert sink.calls == [{
        "raw_question": "你们卖手机吗", "source": "self_check",
        "reason": REFUSAL[:200], "conversation_id": cid,
        "original_question": "你们卖手机吗",     # G4:无工具早退路径同样带原话
    }]


async def test_tool_timeouts_forwarded_to_registry(store):
    """ChatService.tool_timeouts 透传 ToolRegistry(per-tool override):
    默认 0.2s 兜不住 0.3s 的 query_faq → ok False;override 放宽后工具成功 + sources 正常出。"""

    @tool
    async def query_faq(keyword: str, category: str = "") -> str:
        """0.3s 才返回的假检索(名字必须是 query_faq:慢于默认超时、快于 override)。
        Args: keyword: 任意词;category: 类目"""
        await asyncio.sleep(0.3)
        return json.dumps({"results": FAQ_RESULTS}, ensure_ascii=False)

    def build(**kw) -> ChatService:
        model = ScriptedChatModel(scripted=[
            AIMessage(content="", tool_calls=[FAQ_CALL]),
            AIMessage(content="满 99 元包邮 [1]"),
        ])
        return ChatService(store=store, llm=model, token_budget=3000,
                           tools_builder=lambda cid, user_message=None: [query_faq],
                           tool_timeout_seconds=0.2, tool_max_retries=0, **kw)

    base = build()
    cid = await base.ensure_conversation(None, "guest")
    events = await _collect(base, cid, "邮费多少")
    assert events[1] == {"type": "tool", "name": "query_faq", "status": "done", "ok": False}

    faster = build(tool_timeouts={"query_faq": 1.0})
    cid2 = await faster.ensure_conversation(None, "guest")
    events2 = await _collect(faster, cid2, "邮费多少")
    assert events2[1] == {"type": "tool", "name": "query_faq", "status": "done", "ok": True}
    assert events2[2] == {"type": "sources", "conversation_id": cid2, "items": FAQ_RESULTS}
