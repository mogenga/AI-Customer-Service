# app/repositories/messages.py
"""messages 表数据访问 + LangChain 消息 ↔ 行 双向映射(映射为纯函数,无 DB 依赖可单测)。"""
import json
from collections.abc import Iterable, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ConversationORM, MessageORM

__all__ = ["MessageRepo", "messages_to_rows", "rows_to_messages"]


def _parse_tool_calls(raw) -> list[dict]:
    calls = json.loads(raw) if isinstance(raw, str) else raw
    return [{"id": c["id"], "name": c["name"], "args": c.get("args") or {}} for c in calls]


def rows_to_messages(rows: Iterable[MessageORM]) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    for r in rows:
        if r.role == "user":
            out.append(HumanMessage(content=r.content or ""))
        elif r.role == "assistant":
            if r.tool_calls:
                out.append(AIMessage(content=r.content or "", tool_calls=_parse_tool_calls(r.tool_calls)))
            else:
                out.append(AIMessage(content=r.content or ""))
        elif r.role == "tool":
            out.append(ToolMessage(content=r.content or "", tool_call_id=r.tool_call_id or ""))
        else:
            raise ValueError(f"未知消息 role: {r.role}")
    return out


def messages_to_rows(conversation_id: int, messages: Sequence[BaseMessage]) -> list[MessageORM]:
    rows: list[MessageORM] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            rows.append(MessageORM(conversation_id=conversation_id, role="user", content=m.text))
        elif isinstance(m, ToolMessage):
            rows.append(MessageORM(conversation_id=conversation_id, role="tool",
                                   content=m.text, tool_call_id=m.tool_call_id))
        elif isinstance(m, AIMessage):
            if m.tool_calls:
                rows.append(MessageORM(
                    conversation_id=conversation_id, role="assistant",
                    content=m.text or None,     # 纯工具申请正文为空 → NULL
                    tool_calls=[{"id": tc["id"], "name": tc["name"], "args": tc["args"]} for tc in m.tool_calls],
                ))
            else:
                rows.append(MessageORM(conversation_id=conversation_id, role="assistant", content=m.text))
        else:
            raise ValueError(f"不支持持久化的消息类型: {type(m).__name__}")
    return rows


class MessageRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def append(self, conversation_id: int, messages: Sequence[BaseMessage]) -> None:
        self.session.add_all(messages_to_rows(conversation_id, messages))
        if messages:
            # 侧栏排序 = 最近活动(I2):列表按 conversations.updated_at 倒序,append 不碰它
            # 就退化成创建序。显式 NOW() 而非靠 ORM onupdate——本事务没改会话对象,那钩子
            # 不会触发;与消息同事务提交,不额外开事务。
            await self.session.execute(
                update(ConversationORM)
                .where(ConversationORM.id == conversation_id)
                .values(updated_at=func.now())
            )
        await self.session.commit()

    async def get_history(self, conversation_id: int) -> list[BaseMessage]:
        result = await self.session.execute(
            select(MessageORM)
            .where(MessageORM.conversation_id == conversation_id)
            .order_by(MessageORM.id.asc())
        )
        return rows_to_messages(result.scalars().all())

    async def load_mining_conversations(self, min_user_turns: int = 1) -> list[dict]:
        """挖矿取数:每个会话的 user/assistant 消息拼 transcript(tool 帧排除)。"""
        result = await self.session.execute(
            select(MessageORM).where(MessageORM.role.in_(("user", "assistant"))).order_by(MessageORM.id.asc())
        )
        rows = result.scalars().all()
        by_conv: dict[int, list[MessageORM]] = {}
        for r in rows:
            by_conv.setdefault(r.conversation_id, []).append(r)
        out = []
        for cid, msgs in by_conv.items():
            user_turns = sum(1 for m in msgs if m.role == "user")
            if user_turns < min_user_turns:
                continue
            transcript = "\n".join(f"{'用户' if m.role == 'user' else '客服'}:{m.content or ''}" for m in msgs)
            out.append({"conversation_id": cid, "transcript": transcript, "user_turns": user_turns})
        return out
