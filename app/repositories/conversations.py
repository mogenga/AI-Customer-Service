# app/repositories/conversations.py
"""conversations 表:会话壳的解析与状态流转。"""
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ConversationORM

__all__ = ["ConversationRepo"]


class ConversationRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_or_create(self, cid_hint: str | None, user_id: str) -> int:
        """hint 可解析为数字且行存在 → 返回;否则新建。auto_increment 无法沿用任意 id。"""
        # isdecimal 而非 isdigit:上标数字("²")过 isdigit 却过不了 int(),会 500
        if cid_hint and cid_hint.isdecimal():
            row = await self.session.get(ConversationORM, int(cid_hint))
            if row is not None:
                return row.id
        row = ConversationORM(user_id=user_id, status="进行中")
        self.session.add(row)
        await self.session.commit()
        await self.session.refresh(row)
        return row.id

    async def set_status(self, cid: int, status: str) -> None:
        row = await self.session.get(ConversationORM, cid)
        if row is None:
            raise ValueError(f"会话不存在: {cid}")
        row.status = status
        await self.session.commit()
