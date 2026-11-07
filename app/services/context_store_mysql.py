# app/services/context_store_mysql.py
"""MySQL 版上下文仓储:conversations / messages / conversation_summaries 三表之上实现 ContextStore。

与协议(见 context_store.py)逐条对齐:
- load_context:锚点二元组 + 投影 + 消息行一次读齐;行过滤在 SQL 侧表达(老会话
  tool 行与空正文 assistant 行不参与对齐与分层,spec D2),按 id 升序;
- save_layer1_from:单 UPDATE conversations.layer1_from_msg_id(降级只挪 id 不搬数据,D4);
- append_summary:单事务——seq = COALESCE(MAX(seq),0)+1(同会话)→ INSERT 段 →
  读全部段落按 seq 拼 \\n\\n 重建投影 → UPDATE conversations 推进 summary_upto →
  返回 seq(D5)。
- 不存在的会话:load 返回全空 snapshot,save/append 抛 ValueError。
"""
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import ConversationORM, ConversationSummaryORM, MessageORM
from app.services.context_store import ContextRow, ContextSnapshot


def _to_cid(conversation_id: str) -> int | None:
    """会话 id 只认十进制数字串;其余按「不存在」处理。

    isdecimal 而非 isdigit:上标数字("²")过 isdigit 却过不了 int(),会 500。
    长度上限 20 位同 routes_conversations:再长的纯数字串会撞 CPython 3.11+ 的
    int() 4300 位限制抛 ValueError(4000 位以内 int() 成功但查无此行,同样按缺失)。
    """
    if not conversation_id.isdecimal() or len(conversation_id) > 20:
        return None
    return int(conversation_id)


def _missing(conversation_id: str) -> ValueError:
    return ValueError(f"会话不存在: {conversation_id}")


class MysqlContextStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._sf = session_factory

    async def load_context(self, conversation_id: str) -> ContextSnapshot:
        cid = _to_cid(conversation_id)
        if cid is None:
            return ContextSnapshot(summary_upto=None, layer1_from=None, summary="", rows=[])
        async with self._sf() as session:
            conv = await session.get(ConversationORM, cid)
            if conv is None:
                return ContextSnapshot(summary_upto=None, layer1_from=None, summary="", rows=[])
            result = await session.execute(
                select(MessageORM.id, MessageORM.role, MessageORM.content)
                .where(
                    MessageORM.conversation_id == cid,
                    # spec D2:只留 user 原话与带正文的 assistant 终稿(与 _keep_row 同一条规则)。
                    # tool_calls IS NULL 是持久化谓词的反面镜像(终审 I1):_is_persisted 不认带
                    # tool_calls 的 AI,读取侧若留着「tool_calls + 正文」的 ch02–06 老行,重启
                    # 重灌会把它重建为 AI(tool_calls, 正文),两侧持久化条数错位、后续行串位。
                    or_(
                        MessageORM.role == "user",
                        and_(
                            MessageORM.role == "assistant",
                            MessageORM.content.is_not(None),
                            MessageORM.content != "",
                            MessageORM.tool_calls.is_(None),
                        ),
                    ),
                )
                .order_by(MessageORM.id.asc())
            )
            rows = [ContextRow(msg_id=r.id, role=r.role, content=r.content or "") for r in result.all()]
            return ContextSnapshot(
                summary_upto=conv.summary_upto_msg_id,
                layer1_from=conv.layer1_from_msg_id,
                summary=conv.summary or "",
                rows=rows,
            )

    async def save_layer1_from(self, conversation_id: str, msg_id: int) -> None:
        cid = _to_cid(conversation_id)
        if cid is None:
            raise _missing(conversation_id)
        async with self._sf() as session:
            conv = await session.get(ConversationORM, cid)
            if conv is None:
                raise _missing(cid)
            conv.layer1_from_msg_id = msg_id
            await session.commit()

    async def append_summary(self, conversation_id: str, from_msg_id: int, upto_msg_id: int, content: str) -> int:
        cid = _to_cid(conversation_id)
        if cid is None:
            raise _missing(conversation_id)
        async with self._sf() as session:
            conv = await session.get(ConversationORM, cid)
            if conv is None:
                raise _missing(cid)
            seq = (await session.execute(
                select(func.coalesce(func.max(ConversationSummaryORM.seq), 0))
                .where(ConversationSummaryORM.conversation_id == cid)
            )).scalar_one() + 1
            session.add(ConversationSummaryORM(
                conversation_id=cid, seq=seq, from_msg_id=from_msg_id,
                upto_msg_id=upto_msg_id, content=content,
            ))
            await session.flush()  # INSERT 先落地,下面的投影重读才看得到新段(单事务内)
            projection = "\n\n".join((await session.execute(
                select(ConversationSummaryORM.content)
                .where(ConversationSummaryORM.conversation_id == cid)
                .order_by(ConversationSummaryORM.seq.asc())
            )).scalars().all())
            conv.summary = projection
            conv.summary_upto_msg_id = upto_msg_id
            await session.commit()
            return seq
