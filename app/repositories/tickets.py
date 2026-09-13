# app/repositories/tickets.py
"""tickets 表:人工工单落地与工单号生成。"""
from datetime import date

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import TicketORM

__all__ = ["TicketRepo"]


class TicketRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, conversation_id: int, description: str, ticket_type: str) -> str:
        """工单号 = T + 日期 + 当日最大序号+1(三位补零);主键冲突整体重试一次。"""
        last_exc: Exception | None = None
        for _ in range(2):
            ticket_no = await self._next_ticket_no()
            try:
                self.session.add(TicketORM(
                    ticket_no=ticket_no, conversation_id=conversation_id,
                    description=description, ticket_type=ticket_type,
                ))
                await self.session.commit()
                return ticket_no
            except IntegrityError as exc:
                last_exc = exc
                await self.session.rollback()
        raise RuntimeError(f"工单号生成冲突,重试仍失败: {last_exc}")

    async def _next_ticket_no(self) -> str:
        prefix = f"T{date.today():%Y%m%d}"
        max_no = (await self.session.execute(
            select(func.max(TicketORM.ticket_no)).where(TicketORM.ticket_no.like(prefix + "%"))
        )).scalar()
        seq = int(max_no[len(prefix):]) + 1 if max_no else 1
        return f"{prefix}{seq:03d}"
