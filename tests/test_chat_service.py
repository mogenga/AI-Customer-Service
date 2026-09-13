# tests/test_chat_service.py
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.services.chat_service import ChatService
from app.services.session_store import InMemorySessionStore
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
