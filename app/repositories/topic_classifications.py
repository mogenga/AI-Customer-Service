# app/repositories/topic_classifications.py
"""ch10 归类结果表:旁路批处理只追加不覆盖,同一个问题归过一次就跳过。只说 SQL 不说业务。"""
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import LowConfidenceQuestionORM, ReviewQueueORM, TopicClassificationORM

__all__ = ["TopicClassificationsRepo"]


class TopicClassificationsRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def insert_many(self, rows: list[dict]) -> int:
        """批量落归类结果,单事务提交;已归类的 question_id 跳过(不覆盖),返回实际插入条数。

        rows = [{"question_id": int, "labels": list[str]}]。先查一遍已存在的 id 再整批 add_all:
        批处理重跑时整批多半已归类,省掉逐行撞唯一键的异常路径。
        """
        ids = [r["question_id"] for r in rows]
        if not ids:
            return 0
        existing = set((await self.session.execute(
            select(TopicClassificationORM.question_id)
            .where(TopicClassificationORM.question_id.in_(ids)))).scalars().all())
        fresh = [r for r in rows if r["question_id"] not in existing]
        if fresh:
            self.session.add_all([
                TopicClassificationORM(question_id=r["question_id"], labels=r["labels"])
                for r in fresh])
            await self.session.commit()
        return len(fresh)

    async def list_unclassified(self, limit: int = 500) -> list[dict]:
        """尚未归类的问题 + 归类要喂的文本,id 升序;空文本(三路皆空)不占批次名额。

        文本三级回退:归并后的标准化问法 → 用户原话(检索闸蒸馏前) → 池里 raw_question。
        """
        text_col = func.coalesce(
            ReviewQueueORM.normalized_question,
            LowConfidenceQuestionORM.original_question,
            LowConfidenceQuestionORM.raw_question,
        )
        stmt = (
            select(LowConfidenceQuestionORM.id, text_col.label("text"))
            .outerjoin(TopicClassificationORM,
                       TopicClassificationORM.question_id == LowConfidenceQuestionORM.id)
            .outerjoin(ReviewQueueORM,
                       ReviewQueueORM.id == LowConfidenceQuestionORM.matched_review_id)
            .where(TopicClassificationORM.id.is_(None), text_col != "")
            .order_by(LowConfidenceQuestionORM.id.asc())
            .limit(limit)
        )
        rows = (await self.session.execute(stmt)).all()
        return [{"question_id": qid, "text": txt} for qid, txt in rows]

    async def list_all_with_text(self) -> list[dict]:
        """全部归类结果 + 同款三级回退文本,question_id 升序(主题分布页一次全捞,Python 侧聚合)。"""
        text_col = func.coalesce(
            ReviewQueueORM.normalized_question,
            LowConfidenceQuestionORM.original_question,
            LowConfidenceQuestionORM.raw_question,
        )
        stmt = (
            select(TopicClassificationORM.question_id, TopicClassificationORM.labels,
                   text_col.label("text"), TopicClassificationORM.classified_at)
            .join(LowConfidenceQuestionORM,
                  TopicClassificationORM.question_id == LowConfidenceQuestionORM.id)
            .outerjoin(ReviewQueueORM,
                       ReviewQueueORM.id == LowConfidenceQuestionORM.matched_review_id)
            .order_by(TopicClassificationORM.question_id.asc())
        )
        rows = (await self.session.execute(stmt)).all()
        return [{"question_id": qid, "labels": labels, "text": txt, "classified_at": ts}
                for qid, labels, txt, ts in rows]

    async def count(self) -> int:
        return (await self.session.execute(
            select(func.count()).select_from(TopicClassificationORM))).scalar_one()

    async def latest_classified_at(self) -> datetime | None:
        """最近一次归类时间;空表返回 None。"""
        return (await self.session.execute(
            select(func.max(TopicClassificationORM.classified_at)))).scalar_one_or_none()
