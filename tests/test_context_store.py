# tests/test_context_store.py
"""ContextStore 契约:锚点 / 投影 / 分段摘要(MySQL 集成例 + InMemory 同例)。

播种对齐 spec D2 的「老会话脏数据」形态:role='tool' 行与 content 为 NULL 的
assistant 行混在消息里,读取侧过滤后只剩 user 与带正文 assistant。每个集成例
try/finally 清理播种行,不给共享演示库留尸。
"""
import uuid

import pytest
import sqlalchemy as sa

from app.db.models import ConversationORM, ConversationSummaryORM, MessageORM
from app.services.context_store import ContextRow, InMemoryContextStore
from app.services.context_store_mysql import MysqlContextStore

_MISSING = "999999999"  # 不存在的会话 id(演示库到不了这个量级)


# ── 播种与清理(integration 专用)────────────────────────────────────

async def _seed(session_factory) -> tuple[int, list[int]]:
    """建会话 + 5 条消息(第 2/3 条是脏行:空正文工具申请与工具结果),返回 (cid, 按 id 升序的 ids)。"""
    async with session_factory() as s:
        conv = ConversationORM(user_id=f"ctx-{uuid.uuid4().hex[:8]}")
        s.add(conv)
        await s.flush()
        raw = [
            ("user", "订单 1001 什么时候发货", None, None),
            ("assistant", None, [{"id": "c1", "name": "query_order", "args": {"order_id": "1001"}}], None),
            ("tool", "已发货", None, "c1"),
            ("assistant", "您的订单 1001 已由顺丰发出", None, None),
            ("user", "好的谢谢", None, None),
        ]
        pending = [
            MessageORM(conversation_id=conv.id, role=role, content=content, tool_calls=tc, tool_call_id=tid)
            for role, content, tc, tid in raw
        ]
        s.add_all(pending)
        await s.flush()
        ids = [row.id for row in pending]
        assert ids == sorted(ids)  # MySQL 自增按插入顺序发 id;乱序说明播种假设破了,当场炸
        await s.commit()
    return conv.id, ids


async def _cleanup(session_factory, cid: int) -> None:
    """删播种的会话与消息/摘要行(先子后父,FK 是 RESTRICT)。"""
    async with session_factory() as s:
        await s.execute(sa.delete(MessageORM).where(MessageORM.conversation_id == cid))
        await s.execute(sa.delete(ConversationSummaryORM).where(ConversationSummaryORM.conversation_id == cid))
        await s.execute(sa.delete(ConversationORM).where(ConversationORM.id == cid))
        await s.commit()


# ── MySQL 集成例 ────────────────────────────────────────────────────

@pytest.mark.integration
async def test_load_filters_tool_and_null_rows(session_factory):
    """老会话脏数据(tool 行、空正文 assistant 行)读取侧滤掉,只剩 user + 正文 assistant,按 id 升序。"""
    cid, ids = await _seed(session_factory)
    try:
        snap = await MysqlContextStore(session_factory).load_context(str(cid))
        assert [(r.msg_id, r.role) for r in snap.rows] == [
            (ids[0], "user"), (ids[3], "assistant"), (ids[4], "user")]
        assert snap.rows[0].content == "订单 1001 什么时候发货"
        assert snap.rows[1].content == "您的订单 1001 已由顺丰发出"
        assert (snap.summary_upto, snap.layer1_from, snap.summary) == (None, None, "")  # 无锚点的新会话
    finally:
        await _cleanup(session_factory, cid)


@pytest.mark.integration
async def test_append_summary_seq_projection_and_anchor(session_factory):
    """两次 append → seq 1,2;summary 投影列 = 两段按 \\n\\n 拼接;锚点推进到第二段 upto。"""
    cid, ids = await _seed(session_factory)
    try:
        store = MysqlContextStore(session_factory)
        seq1 = await store.append_summary(str(cid), ids[0], ids[0], "用户问订单 1001 何时发货")
        seq2 = await store.append_summary(str(cid), ids[1], ids[4], "客服答复已发货,用户确认收下")
        assert (seq1, seq2) == (1, 2)
        snap = await store.load_context(str(cid))
        assert snap.summary == "用户问订单 1001 何时发货\n\n客服答复已发货,用户确认收下"
        assert snap.summary_upto == ids[4]
        async with session_factory() as s:  # 直读 DB 复核投影列与段落表,不只信 store 自己的输出
            conv = await s.get(ConversationORM, cid)
            segs = (await s.execute(
                sa.select(ConversationSummaryORM)
                .where(ConversationSummaryORM.conversation_id == cid)
                .order_by(ConversationSummaryORM.seq.asc()))).scalars().all()
        assert conv.summary == snap.summary and conv.summary_upto_msg_id == ids[4]
        assert [(x.seq, x.from_msg_id, x.upto_msg_id, x.content) for x in segs] == [
            (1, ids[0], ids[0], "用户问订单 1001 何时发货"),
            (2, ids[1], ids[4], "客服答复已发货,用户确认收下"),
        ]
    finally:
        await _cleanup(session_factory, cid)


@pytest.mark.integration
async def test_save_layer1_from_roundtrip(session_factory):
    """降级写锚点 → 读回来(锚点只挪 id 不搬数据)。"""
    cid, ids = await _seed(session_factory)
    try:
        store = MysqlContextStore(session_factory)
        await store.save_layer1_from(str(cid), ids[2])
        assert (await store.load_context(str(cid))).layer1_from == ids[2]
    finally:
        await _cleanup(session_factory, cid)


@pytest.mark.integration
async def test_load_missing_conversation_empty_snapshot(session_factory):
    """不存在的会话 → 全空 snapshot(锚点 None、投影空串、零行),不抛错。"""
    snap = await MysqlContextStore(session_factory).load_context(_MISSING)
    assert (snap.summary_upto, snap.layer1_from, snap.summary, snap.rows) == (None, None, "", [])


@pytest.mark.integration
async def test_save_append_missing_conversation_raise(session_factory):
    """不存在的会话:save_layer1_from / append_summary 都抛 ValueError。"""
    store = MysqlContextStore(session_factory)
    with pytest.raises(ValueError):
        await store.save_layer1_from(_MISSING, 1)
    with pytest.raises(ValueError):
        await store.append_summary(_MISSING, 1, 2, "x")


# ── InMemory 同例(无 DB,任何环境跑)────────────────────────────────

def _mem_rows() -> list[ContextRow]:
    """与 MySQL 播种同构的行(含两条脏行),msg_id 手排。"""
    return [
        ContextRow(msg_id=1, role="user", content="订单 1001 什么时候发货"),
        ContextRow(msg_id=2, role="assistant", content=""),  # 老数据脏行:空正文申请
        ContextRow(msg_id=3, role="tool", content="已发货"),  # 老数据脏行:工具结果
        ContextRow(msg_id=4, role="assistant", content="您的订单 1001 已由顺丰发出"),
        ContextRow(msg_id=5, role="user", content="好的谢谢"),
    ]


async def test_memory_load_filters_tool_and_null_rows():
    store = InMemoryContextStore()
    store.seed("1", _mem_rows())
    snap = await store.load_context("1")
    assert [(r.msg_id, r.role) for r in snap.rows] == [(1, "user"), (4, "assistant"), (5, "user")]
    assert snap.rows[1].content == "您的订单 1001 已由顺丰发出"
    assert (snap.summary_upto, snap.layer1_from, snap.summary) == (None, None, "")


async def test_memory_append_summary_seq_projection_and_anchor():
    store = InMemoryContextStore()
    store.seed("1", _mem_rows())
    assert await store.append_summary("1", 1, 1, "第一段") == 1
    assert await store.append_summary("1", 2, 5, "第二段") == 2
    snap = await store.load_context("1")
    assert snap.summary == "第一段\n\n第二段"
    assert snap.summary_upto == 5 and snap.layer1_from is None


async def test_memory_save_layer1_from_roundtrip():
    store = InMemoryContextStore()
    store.seed("1", _mem_rows())
    await store.save_layer1_from("1", 3)
    assert (await store.load_context("1")).layer1_from == 3


async def test_memory_load_missing_conversation_empty_snapshot():
    snap = await InMemoryContextStore().load_context("404")
    assert (snap.summary_upto, snap.layer1_from, snap.summary, snap.rows) == (None, None, "", [])


async def test_memory_save_append_missing_conversation_raise():
    store = InMemoryContextStore()
    with pytest.raises(ValueError):
        await store.save_layer1_from("404", 1)
    with pytest.raises(ValueError):
        await store.append_summary("404", 1, 2, "x")
