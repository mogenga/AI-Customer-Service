# tests/test_turn_log.py
"""log_turn 落库过滤(D1)单测:turn_messages 里只有 user 原话与 assistant 终稿允许
落 messages 表——ToolMessage 与带 tool_calls 的空正文 AI 只活在进程内 checkpoint
(层 1 可见、层 2 压成一行标识、进梗概或消亡),数条数看不见它们涨,触发必须看用量。
fake store 只记录 append 收到什么(同 tests 既有 fake 风格),不触真存储。
"""
import logging

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.graph.nodes.turn_log import _persistable, make_log_turn


class _RecordingStore:
    """只记录 append 入参的假 store(本文件不关心历史回读)。"""

    def __init__(self) -> None:
        self.cids: list = []
        self.appended: list[list] = []

    async def append(self, conversation_id, messages):
        self.cids.append(conversation_id)
        self.appended.append(list(messages))


def _config(cid: str = "c-1"):
    return {"configurable": {"thread_id": cid}}


def _tool_turn() -> list:
    """一轮典型 ReAct 往返:用户原话 + 申请单(空正文 AI) + 工具回执 + 最终回答。"""
    return [
        HumanMessage(content="订单 1001 到哪了"),
        AIMessage(content="", tool_calls=[
            {"name": "query_order", "args": {"order_id": "1001"}, "id": "call_1"}]),
        ToolMessage(content='{"status": "已发货"}', tool_call_id="call_1"),
        AIMessage(content="好的,已发货"),
    ]


def test_persistable_filters_tool_and_bare_tool_calls():
    """D1:带 tool_calls 的空正文 AI 与 ToolMessage 不落表,只剩用户原话与最终回答。"""
    turn = _tool_turn()

    kept = _persistable(turn)

    assert len(kept) == 2
    assert isinstance(kept[0], HumanMessage) and kept[0].content == "订单 1001 到哪了"
    assert isinstance(kept[1], AIMessage) and not kept[1].tool_calls
    assert kept[1].content == "好的,已发货"
    assert not any(isinstance(m, ToolMessage) for m in kept)


def test_empty_reply_not_persisted():
    """空正文/纯空白 AI 不落表(空申请单、空白终稿都归此类)。"""
    turn = [HumanMessage(content="在吗"), AIMessage(content="  "), AIMessage(content="")]

    kept = _persistable(turn)

    assert len(kept) == 1 and isinstance(kept[0], HumanMessage)
    assert kept[0].content == "在吗"


async def test_log_turn_uses_filter(caplog):
    """log_turn 持久化走 _persistable:append 恰收过滤结果;汇总日志带 persisted=2/4。"""
    store = _RecordingStore()

    with caplog.at_level(logging.INFO, logger="app.graph.nodes.turn_log"):
        out = await make_log_turn(store)({"turn_messages": _tool_turn()}, _config("c-1"))

    assert out == {}
    assert store.cids == ["c-1"]
    assert len(store.appended) == 1
    persisted = store.appended[0]
    assert len(persisted) == 2                       # 4 条 turn → 2 条落表
    assert isinstance(persisted[0], HumanMessage)
    assert isinstance(persisted[1], AIMessage) and not persisted[1].tool_calls
    assert persisted[1].content == "好的,已发货"
    assert "persisted=2/4" in caplog.text
