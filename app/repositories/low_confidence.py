# app/repositories/low_confidence.py
"""低置信度问题池(ch04):拒答原话入池,ch09 数据飞轮的入口。只说 SQL 不说业务。"""
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import LowConfidenceQuestionORM

__all__ = ["LowConfidenceRepo"]


class LowConfidenceRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def insert(self, *, conversation_id: int | None, raw_question: str,
                     source: str, reason: str | None) -> int:
        """插一条并提交,返回主键(仓方法自带提交,与 knowledge_chunks/qa_staging 同约定)。"""
        row = LowConfidenceQuestionORM(
            conversation_id=conversation_id, raw_question=raw_question,
            source=source, reason=reason,
        )
        self.session.add(row)
        await self.session.commit()
        return int(row.id)
