# tests/test_context_store.py
"""ContextStore 契约:锚点 / 投影 / 分段摘要(MySQL 集成例 + InMemory 同例)。

播种对齐 spec D2 的「老会话脏数据」形态:role='tool' 行与 content 为 NULL 的
assistant 行混在消息里,读取侧过滤后只剩 user 与带正文 assistant。每个集成例
try/finally 清理播种行,不给共享演示库留尸。
"""
import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy import and_, or_, select

from app.db.models import ConversationORM, ConversationSummaryORM, MessageORM
from app.repositories.messages import rows_to_messages
from app.services.context_assembler import _is_persisted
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
        # tool_calls 只在真带申请单时传:显式传 None 会被 JSON 类型绑定成 JSON 'null'
        # 字面量(列存 'null' 而非 SQL NULL),与生产落库形态(messages_to_rows 无申请单
        # 不传该键 → SQL NULL)不符,读取侧的 tool_calls IS NULL 过滤会误伤。
        pending = [
            MessageORM(**{"conversation_id": conv.id, "role": role, "content": content,
                          "tool_call_id": tid, **({"tool_calls": tc} if tc is not None else {})})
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
async def test_load_excludes_legacy_tool_calls_with_text_rows(session_factory):
    """I1 回归(终审):ch02–06 落过「tool_calls + 正文」的 assistant 行,读取侧剔除——
    持久化谓词不认它(_persistable/_is_persisted 都排除带 tool_calls 的 AI),读取器
    若留着,重灌会把该行重建为 AI(tool_calls, 正文)进 checkpoint,两侧条数错位。"""
    async with session_factory() as s:
        conv = ConversationORM(user_id=f"ctx-legacy-{uuid.uuid4().hex[:8]}")
        s.add(conv)
        await s.flush()
        rows = [
            MessageORM(conversation_id=conv.id, role="user", content="订单 1001 怎么还没到"),
            # legacy 形态:起了工具又带了正文(旧版把回答写进同一条,正文非空)
            MessageORM(conversation_id=conv.id, role="assistant", content="我帮您查一下",
                       tool_calls=[{"id": "c1", "name": "query_order", "args": {"order_id": "1001"}}]),
            MessageORM(conversation_id=conv.id, role="tool", content="已发货", tool_call_id="c1"),
            MessageORM(conversation_id=conv.id, role="assistant", content="已由顺丰发出"),
        ]
        s.add_all(rows)
        await s.flush()
        ids = [r.id for r in rows]
        await s.commit()
    try:
        snap = await MysqlContextStore(session_factory).load_context(str(conv.id))
        assert [(r.msg_id, r.role) for r in snap.rows] == [
            (ids[0], "user"), (ids[3], "assistant")]
    finally:
        await _cleanup(session_factory, conv.id)


def test_to_cid_rejects_overlong_and_non_decimal():
    """会话 id 解析与 routes_conversations 同口径(终审 Minor):非十进制、上位数字
    与超 20 位(列宽 BIGINT unsigned;更长的纯数字串会撞 int() 4300 位限制)一律
    按「不存在」处理,不抛 ValueError。"""
    from app.services.context_store_mysql import _to_cid

    assert _to_cid("123") == 123
    assert _to_cid("1" * 20) == int("1" * 20)          # 20 位边界仍合法(≤ 列宽)
    assert _to_cid("1" * 21) is None                   # 21 位超列宽 → 不存在
    assert _to_cid("9" * 5000) is None                 # 避开 int() 4300 位限制
    assert _to_cid("abc") is None
    assert _to_cid("²") is None                        # isdigit 过、int() 不过的上位数字
    assert _to_cid("-1") is None                       # BIGINT unsigned 无负数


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


# ── I1 谓词 parity:读取器 ↔ 持久化谓词(纯函数,任何环境跑)────────────

def _row_shapes() -> list[tuple[str, str | None, list | None]]:
    """messages 表能出现的全部 (role, content, tool_calls) 形态组合(含 legacy 时代产物)。"""
    tc = [{"id": "c1", "name": "query_order", "args": {"order_id": "1001"}}]
    return [
        ("user", "订单 1001 到哪了", None),        # 常规 user
        ("user", "", None),                        # 空正文 user(极端老数据,按 user 保留)
        ("assistant", "已发货,请查收", None),      # 常规终稿:两侧都认
        ("assistant", "", None),                   # 空正文申请:两侧都不认(无正文)
        ("assistant", None, None),                 # NULL 正文:两侧都不认
        ("assistant", "我帮您查一下", tc),          # legacy「tool_calls + 正文」:两侧都不认(I1)
        ("assistant", None, tc),                   # 常规工具申请(正文 NULL):两侧都不认
        ("assistant", "", tc),                     # 常规工具申请(正文空串):两侧都不认
        ("tool", "已发货", None),                  # 工具结果行:两侧都不认
    ]


def _memory_kept(shape) -> bool:
    """InMemory 读取器口径:播种单行后 load_context 是否放行。"""
    import asyncio

    role, content, tc = shape
    store = InMemoryContextStore()
    store.seed("1", [ContextRow(msg_id=1, role=role, content=content or "",
                                tool_calls=tc)])
    return asyncio.run(store.load_context("1")).rows != []


def _mysql_predicate_kept_in_python(shape) -> bool:
    """MySQL 读取器的 WHERE 条件在纯 Python 侧逐项复刻(见 context_store_mysql.load_context
    的 or_/and_,tool_calls 字节 IS NULL)。SQL 侧真行为由上面的集成例覆盖。"""
    role, content, tc = shape
    return role == "user" or (role == "assistant"
                              and content is not None and content != "" and tc is None)


def _persisted_after_roundtrip(shape) -> bool:
    """读取器放行的行经 rows_to_messages 还原后,是否恰为 _is_persisted 的一条消息。"""
    role, content, tc = shape
    if not _mysql_predicate_kept_in_python(shape):
        return False
    orm = MessageORM(id=1, conversation_id=1, role=role, content=content, tool_calls=tc)
    msgs = rows_to_messages([orm])
    return len(msgs) == 1 and _is_persisted(msgs[0])


def test_reader_predicate_parity_with_persisted_kind():
    """I1 parity:每个行形态,读取器放行 ⇔ rows_to_messages 还原出恰好一条 _is_persisted
    消息——两种实现同一条规则。legacy「tool_calls + 正文」形态必须两侧都不认(修复前
    读取器放行、谓词不认,重启重灌条数错位)。"""
    for shape in _row_shapes():
        mem = _memory_kept(shape)
        sql = _mysql_predicate_kept_in_python(shape)
        assert mem == sql, f"两实现读取口径分歧: {shape}"
        assert sql == _persisted_after_roundtrip(shape), f"读取器与持久化谓词分歧: {shape}"

    # I1 定点断言:legacy 形态两侧都不在场(锁死本条修复,防回潮)
    legacy = ("assistant", "我帮您查一下", [{"id": "c1", "name": "query_order", "args": {}}])
    assert _memory_kept(legacy) is False
    assert _mysql_predicate_kept_in_python(legacy) is False
    assert _persisted_after_roundtrip(legacy) is False
    # 与 _keep_row/_is_persisted 的直接断言(真函数,不只口头复刻)
    from app.services.context_store import _keep_row
    assert _keep_row("assistant", "我帮您查一下", legacy[2]) is False
    restored = rows_to_messages([MessageORM(id=1, conversation_id=1, role="assistant",
                                            content="我帮您查一下", tool_calls=legacy[2])])[0]
    assert _is_persisted(restored) is False


async def test_memory_save_append_missing_conversation_raise():
    store = InMemoryContextStore()
    with pytest.raises(ValueError):
        await store.save_layer1_from("404", 1)
    with pytest.raises(ValueError):
        await store.append_summary("404", 1, 2, "x")
