# tests/test_graph_service.py
"""GraphChatService 服务层桥(Task 8):真 build_graph + ScriptedChatModel + InMemorySessionStore。

四个 brief 用例钉服务层四职责:重启重灌(checkpointer 空 → store 历史裁剪作种子进
LLM)、正常轮由 log_turn 落库(service finally 零重复追加)、中途炸部分保存(ch01
契约)、事件桥逐字透传。事件形态沿 Task 7 实测钉死:astream 单字符串 custom 模式
下 chunk 即 writer 载荷裸 dict,service 直取直 yield。每用例显式新 InMemorySaver,
互不污染(重灌语义依赖「checkpointer 空」前提)。
"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.core.config import Settings
from app.graph.builder import build_graph
from app.graph.prompts import CHITCHAT_REPLY
from app.graph.state import Toolkit
from app.services.graph_service import GraphChatService
from app.services.session_store import InMemorySessionStore
from tests.fakes import ScriptedChatModel


def _settings(**over) -> Settings:
    kw = {
        "_env_file": None,  # 屏蔽 .env:单测封闭(先例:tests/test_graph_builder.py)
        "llm_base_url": "https://api.test/v1",
        "llm_api_key": "sk-test",
        "llm_model": "test-model",
    }
    kw.update(over)
    return Settings(**kw)


def _no_tools(cid: str, message: str) -> Toolkit:
    """最简 toolkit_builder:零业务工具零检索(先例:test_graph_builder 的 Toolkit([], None, None))。"""
    return Toolkit([], None, None)


def _make_service(intent_json: str, agent_scripted: list[AIMessage] | None = None):
    """service + 真 build_graph:意图与 agent 分喂两个 ScriptedChatModel(intent_llm 参,
    scripted 无跨段次序耦合,先例:tests/test_graph_builder.py)。"""
    intent_model = ScriptedChatModel(scripted=[AIMessage(content=intent_json)])
    agent_model = ScriptedChatModel(scripted=list(agent_scripted or []))
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(), store=store,
                        checkpointer=InMemorySaver(), intent_llm=intent_model)
    service = GraphChatService(graph, store, _settings(), _no_tools)
    return service, store, intent_model, agent_model


async def test_ensure_conversation_passthrough():
    """ensure_conversation 透传 store:routes_chat 调用面不变(ch02 契约)。"""
    service, store, _, _ = _make_service('{"intent": "闲聊"}')
    cid = await service.ensure_conversation(None, "guest")
    assert cid.startswith("c-")
    assert await store.exists(cid)
    # 给了 hint 就沿用(哪怕没见过),InMemorySessionStore 语义
    assert await service.ensure_conversation("fixed-cid", "guest") == "fixed-cid"


async def test_rehydrate_seeds_history_into_llm():
    """重启形态:checkpointer 空但 store 有历史 → 历史裁剪作种子,进 agent 的消息
    含两轮历史文本(验收 2 的测试面)。"""
    service, store, intent_model, agent_model = _make_service(
        '{"intent": "物流"}', [AIMessage(content="您的订单已发货~")])
    await store.append("88", [HumanMessage(content="退货政策是什么"),
                              AIMessage(content="7 天无理由退货")])

    [ev async for ev in service.stream_reply("88", "现在物流到哪了")]

    seen = agent_model.seen[0]
    contents = [m.content for m in seen]
    assert isinstance(seen[0], SystemMessage)          # system 打头,不计数
    assert "退货政策是什么" in contents                # 重灌进来的历史
    assert "7 天无理由退货" in contents
    assert contents[-1] == "现在物流到哪了"            # 本轮原话殿后


async def test_normal_turn_persists_via_log_turn_not_service():
    """正常走完:store 历史 = 完整轮一次落库(human+中间申请单+工具回执+最终回答),
    service finally 零重复追加。"""
    service, store, intent_model, agent_model = _make_service(
        '{"intent": "售后"}',
        [
            AIMessage(content="", tool_calls=[
                {"name": "suggest_actions", "args": {"options": ["human"]}, "id": "call_1"}]),
            AIMessage(content="已为您转接人工客服,请稍候~"),
        ])

    [ev async for ev in service.stream_reply("88", "我要找人工")]

    history = await store.get_history("88")
    assert [type(m).__name__ for m in history] == [
        "HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert history[0].content == "我要找人工"
    assert history[-1].content == "已为您转接人工客服,请稍候~"


async def test_aborted_stream_saves_partial_text():
    """中途炸(ch01 契约):首段 delta 已流出、次段前上游炸 → store 仍新增
    [human, AIMessage(已流出文本)]。"""
    intent_model = ScriptedChatModel(scripted=[AIMessage(content='{"intent": "物流"}')])
    agent_model = ScriptedChatModel(pieces=["您的订单 1001", "已发货,预计今日送达"], fail_at=1)
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(), store=store,
                        checkpointer=InMemorySaver(), intent_llm=intent_model)
    service = GraphChatService(graph, store, _settings(), _no_tools)

    got: list[dict] = []
    with pytest.raises(RuntimeError, match="upstream exploded"):
        async for ev in service.stream_reply("88", "订单 1001 到哪了"):
            got.append(ev)

    # 炸前那一帧事件已正常透传给消费方
    assert got[0] == {"type": "delta", "content": "您的订单 1001"}
    history = await store.get_history("88")
    assert [type(m).__name__ for m in history] == ["HumanMessage", "AIMessage"]
    assert history[0].content == "订单 1001 到哪了"
    assert history[1].content == "您的订单 1001"


async def test_events_yielded_verbatim():
    """事件桥:闲聊题 → stream_reply 逐条 yield 出 writer 载荷(bare dict,逐字段全等)。"""
    service, store, intent_model, agent_model = _make_service('{"intent": "闲聊"}')

    events = [ev async for ev in service.stream_reply("88", "在吗,随便聊聊")]

    assert events == [{"type": "reply", "text": CHITCHAT_REPLY, "kind": "chitchat"}]
    assert agent_model.seen == [] and agent_model.binds == []   # 闲聊路 agent 未执行
