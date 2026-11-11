# app/repositories/low_confidence.py
"""低置信度问题池(ch04):拒答原话入池,ch09 数据飞轮的入口。只说 SQL 不说业务。"""
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import LowConfidenceQuestionORM

__all__ = ["LowConfidenceRepo"]


class LowConfidenceRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def insert(self, *, conversation_id: int | None, raw_question: str,
                     source: str, reason: str | None,
                     original_question: str | None = None,
                     retrieved_chunks: list[dict] | None = None) -> int:
        """插一条并提交,返回主键(仓方法自带提交,与 knowledge_chunks/qa_staging 同约定)。

        original_question(ch04 G4,默认 None 兼容旧调用):检索闸行 raw_question 存模型蒸馏
        关键词,用户原话存这里;自评闸两条本就是原话,可不传。
        retrieved_chunks(ch09):落池当轮召回片段快照,没走检索的入口不传 → 落 SQL NULL。
        """
        row = LowConfidenceQuestionORM(
            conversation_id=conversation_id, raw_question=raw_question,
            original_question=original_question, source=source, reason=reason,
            retrieved_chunks=retrieved_chunks,
        )
        self.session.add(row)
        await self.session.commit()
        return int(row.id)

    async def list_unmatched(self, limit: int = 50) -> list[LowConfidenceQuestionORM]:
        """尚未归并的落池行(飞轮作业的输入),id 升序保证先进先处理。"""
        result = await self.session.execute(
            select(LowConfidenceQuestionORM)
            .where(LowConfidenceQuestionORM.matched_review_id.is_(None))
            .order_by(LowConfidenceQuestionORM.id.asc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def set_matched(self, row_id: int, review_id: int) -> None:
        """回写归并落点:该行退出 list_unmatched,审核详情按 review 反查。"""
        await self.session.execute(
            update(LowConfidenceQuestionORM)
            .where(LowConfidenceQuestionORM.id == row_id)
            .values(matched_review_id=review_id)
        )
        await self.session.commit()

    async def get(self, row_id: int) -> LowConfidenceQuestionORM | None:
        return (await self.session.execute(
            select(LowConfidenceQuestionORM)
            .where(LowConfidenceQuestionORM.id == row_id))).scalar_one_or_none()

    async def list_by_review(self, review_id: int) -> list[LowConfidenceQuestionORM]:
        """某缺口下归并进来的全部用户原话,id 升序(审核详情页「用户原话列表」)。"""
        result = await self.session.execute(
            select(LowConfidenceQuestionORM)
            .where(LowConfidenceQuestionORM.matched_review_id == review_id)
            .order_by(LowConfidenceQuestionORM.id.asc())
        )
        return list(result.scalars().all())
