# app/repositories/low_confidence.py
"""低置信度问题池(ch04):拒答原话入池,ch09 数据飞轮的入口。只说 SQL 不说业务。"""
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import LowConfidenceQuestionORM

__all__ = ["LowConfidenceRepo"]


class LowConfidenceRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def insert(self, *, conversation_id: int | None, raw_question: str,
                     source: str, reason: str | None,
                     original_question: str | None = None) -> int:
        """插一条并提交,返回主键(仓方法自带提交,与 knowledge_chunks/qa_staging 同约定)。

        original_question(ch04 G4,默认 None 兼容旧调用):检索闸行 raw_question 存模型蒸馏
        关键词,用户原话存这里;自评闸两条本就是原话,可不传。
        """
        row = LowConfidenceQuestionORM(
            conversation_id=conversation_id, raw_question=raw_question,
            original_question=original_question, source=source, reason=reason,
        )
        self.session.add(row)
        await self.session.commit()
        return int(row.id)
