# tests/test_message_codec.py
"""消息 ↔ messages 表行 双向映射:四类消息 round-trip 等价。"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.db.models import MessageORM
from app.repositories.messages import messages_to_rows, rows_to_messages


def _row(role, content=None, tool_calls=None, tool_call_id=None):
    return MessageORM(conversation_id=1, role=role, content=content,
                      tool_calls=tool_calls, tool_call_id=tool_call_id)


def test_human_round_trip():
    msgs = [HumanMessage(content="你好")]
    assert rows_to_messages(messages_to_rows(1, msgs)) == msgs


def test_plain_ai_round_trip():
    msgs = [AIMessage(content="您好,有什么可以帮您?")]
    assert rows_to_messages(messages_to_rows(1, msgs)) == msgs


def test_ai_with_tool_calls_round_trip():
    msgs = [AIMessage(content="", tool_calls=[{"id": "call_1", "name": "query_order", "args": {"order_id": "1001"}}])]
    rows = messages_to_rows(1, msgs)
    assert rows[0].role == "assistant"
    assert rows[0].content is None            # 纯工具申请,content 落 NULL
    assert rows[0].tool_calls == [{"id": "call_1", "name": "query_order", "args": {"order_id": "1001"}}]
    assert rows_to_messages(rows) == msgs


def test_tool_message_round_trip():
    msgs = [ToolMessage(content='{"status": "运输中"}', tool_call_id="call_1")]
    rows = messages_to_rows(1, msgs)
    assert rows[0].role == "tool" and rows[0].tool_call_id == "call_1"
    assert rows_to_messages(rows) == msgs


def test_full_turn_round_trip():
    msgs = [
        HumanMessage(content="订单 1001 到哪了"),
        AIMessage(content="", tool_calls=[{"id": "call_9", "name": "query_logistics", "args": {"order_id": "1001"}}]),
        ToolMessage(content='{"carrier": "顺丰"}', tool_call_id="call_9"),
        AIMessage(content="您的订单已发货"),
    ]
    assert rows_to_messages(messages_to_rows(7, msgs)) == msgs
    assert all(r.conversation_id == 7 for r in messages_to_rows(7, msgs))


def test_system_message_rejected():
    with pytest.raises(ValueError):
        messages_to_rows(1, [SystemMessage(content="sys")])


def test_row_to_message_accepts_json_str_tool_calls():
    # 防御:驱动若返回字符串形式 JSON 也能解析
    row = _row("assistant", None, tool_calls='[{"id": "c1", "name": "t", "args": {}}]')
    msg = rows_to_messages([row])[0]
    # 过滤 "type":langchain-core 构造 AIMessage 时会给 tool_calls 规范化补 type 键,非映射契约,
    # 断言只约束契约内的三元组(id/name/args),比写死库内部形态更抗版本变化。
    assert [{k: v for k, v in tc.items() if k != "type"} for tc in msg.tool_calls] == [{"id": "c1", "name": "t", "args": {}}]
