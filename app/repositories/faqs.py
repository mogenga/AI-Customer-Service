# app/repositories/faqs.py
"""faq 表:关键词检索。ch03 起在线检索改走向量库;本仓不再被工具引用,保留作 ch02 历史与 LIKE 转义回归测试载体。"""
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import FaqORM

__all__ = ["FaqRepo"]


class FaqRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def search_like(self, keyword: str, limit: int = 3) -> list[FaqORM]:
        r"""SQL LIKE 关键词检索(question/answer);% _ \ 转义防通配注入。"""
        kw = keyword.strip()
        if not kw:
            return []
        escaped = kw.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")
        pattern = f"%{escaped}%"
        stmt = (
            select(FaqORM)
            .where(or_(FaqORM.question.like(pattern, escape="\\"), FaqORM.answer.like(pattern, escape="\\")))
            .order_by(FaqORM.id.asc())
            .limit(limit)
        )
        return list((await self.session.execute(stmt)).scalars().all())
