# app/repositories/review_queue.py
"""ch09 飞轮两表仓:review_queue(去重后的知识缺口)与 eval_runs(评估轮次流水)。

状态机只在 approve/reject 上收紧:仅「待审」可流转,其余状态返回 False(API 层映射 409);
查重命中只 increment,不改状态——驳回即终审,不复活。
"""
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import EvalRunORM, LowConfidenceQuestionORM, ReviewQueueORM

__all__ = ["EvalRunRepo", "ReviewQueueRepo"]


class ReviewQueueRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(self, review_id: int) -> ReviewQueueORM | None:
        return (await self.session.execute(
            select(ReviewQueueORM).where(ReviewQueueORM.id == review_id))).scalar_one_or_none()

    async def pending_candidates(self, limit: int = 50) -> list[ReviewQueueORM]:
        """查重候选:全部状态(通过/驳回也参与比对,驳回即终审),updated_at 降序取最新。"""
        result = await self.session.execute(
            select(ReviewQueueORM)
            .order_by(ReviewQueueORM.updated_at.desc(), ReviewQueueORM.id.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def create(self, *, normalized_question: str,
                     ai_suggested_answer: str | None) -> int:
        """新缺口入队(occurrence_count=1、待审),提交后返回主键。"""
        row = ReviewQueueORM(normalized_question=normalized_question,
                             ai_suggested_answer=ai_suggested_answer)
        self.session.add(row)
        await self.session.commit()
        return int(row.id)

    async def increment(self, review_id: int) -> None:
        """查重命中:出现次数 +1,状态不变(updated_at 由 DDL 的 ON UPDATE 自动刷新)。"""
        await self.session.execute(
            update(ReviewQueueORM)
            .where(ReviewQueueORM.id == review_id)
            .values(occurrence_count=ReviewQueueORM.occurrence_count + 1)
        )
        await self.session.commit()

    async def create_and_link(self, *, low_conf_id: int, normalized_question: str,
                              ai_suggested_answer: str | None) -> int | None:
        """未命中:新建缺口 + 回写原话归并落点,同一 session 一次提交(spec D14 原子两步写)。

        不调既有 create/set_matched(它们各自提交):中途失败会留下「有缺口没人指」的半截状态。
        回写以 `matched_review_id IS NULL` 为条件(谁先置位谁赢):并发的 on_new 任务
        与本作业可能同时处理同一行,条件 UPDATE 命中 0 行即输家——回滚整笔事务,
        刚建的缺口行一并撤销,不留孤儿,返回 None(调用方按 skipped 计)。
        """
        row = ReviewQueueORM(normalized_question=normalized_question,
                             ai_suggested_answer=ai_suggested_answer)
        self.session.add(row)
        await self.session.flush()       # 拿自增主键再写引用,仍在同一事务内
        linked = await self.session.execute(
            update(LowConfidenceQuestionORM)
            .where(LowConfidenceQuestionORM.id == low_conf_id,
                   LowConfidenceQuestionORM.matched_review_id.is_(None))
            .values(matched_review_id=row.id)
        )
        if linked.rowcount == 0:         # 输竞态/行不存在:撤销新建,别喂出重复缺口
            await self.session.rollback()
            return None
        await self.session.commit()
        return int(row.id)

    async def increment_and_link(self, *, low_conf_id: int, review_id: int) -> bool:
        """查重命中:出现次数 +1(状态不变)+ 回写归并落点;链接丢竞态则整笔回滚返回 False。

        计数与回写同事务、回写以 `matched_review_id IS NULL` 为条件:命中 0 行说明该行
        已被并发路径归并,本笔连计数一起撤销——不会重复累加 `occurrence_count`。
        """
        await self.session.execute(
            update(ReviewQueueORM)
            .where(ReviewQueueORM.id == review_id)
            .values(occurrence_count=ReviewQueueORM.occurrence_count + 1)
        )
        linked = await self.session.execute(
            update(LowConfidenceQuestionORM)
            .where(LowConfidenceQuestionORM.id == low_conf_id,
                   LowConfidenceQuestionORM.matched_review_id.is_(None))
            .values(matched_review_id=review_id)
        )
        if linked.rowcount == 0:
            await self.session.rollback()    # 计数一并撤销:只有赢家能累加
            return False
        await self.session.commit()
        return True

    async def approve(self, review_id: int, approved_answer: str) -> bool:
        """审核通过:仅当前「待审」才落答案并置「通过」;非待审/不存在返回 False。"""
        result = await self.session.execute(
            update(ReviewQueueORM)
            .where(ReviewQueueORM.id == review_id, ReviewQueueORM.review_status == "待审")
            .values(review_status="通过", approved_answer=approved_answer)
        )
        await self.session.commit()
        return result.rowcount == 1

    async def reject(self, review_id: int) -> bool:
        """驳回:仅当前「待审」可驳回;非待审/不存在返回 False。"""
        result = await self.session.execute(
            update(ReviewQueueORM)
            .where(ReviewQueueORM.id == review_id, ReviewQueueORM.review_status == "待审")
            .values(review_status="驳回")
        )
        await self.session.commit()
        return result.rowcount == 1

    # list 放在类体末尾:名字遮蔽内置 list,其后方法再写 list[...] 注解会解析到方法本身
    async def list(self, status: str | None = None, page: int = 1,
                   page_size: int = 20) -> tuple[list[ReviewQueueORM], int]:
        """按 status 过滤的分页列表 + 同口径总数;出现次数降序、id 降序(高频缺口先看)。"""
        stmt = select(ReviewQueueORM).order_by(
            ReviewQueueORM.occurrence_count.desc(), ReviewQueueORM.id.desc())
        count_stmt = select(func.count()).select_from(ReviewQueueORM)
        if status:
            stmt = stmt.where(ReviewQueueORM.review_status == status)
            count_stmt = count_stmt.where(ReviewQueueORM.review_status == status)
        total = (await self.session.execute(count_stmt)).scalar_one()
        rows = (await self.session.execute(
            stmt.offset((page - 1) * page_size).limit(page_size))).scalars().all()
        return list(rows), total


class EvalRunRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def insert(self, *, triggered_by: str, dataset_size: int,
                     metrics: dict) -> int:
        """一轮评估结果落表,提交后返回主键。"""
        row = EvalRunORM(triggered_by=triggered_by, dataset_size=dataset_size,
                         metrics=metrics)
        self.session.add(row)
        await self.session.commit()
        return int(row.id)

    async def list_recent(self, limit: int = 20) -> list[EvalRunORM]:
        """最近若干轮,新→旧(created_at 降序、id 降序)。"""
        result = await self.session.execute(
            select(EvalRunORM)
            .order_by(EvalRunORM.created_at.desc(), EvalRunORM.id.desc())
            .limit(limit)
        )
        return list(result.scalars().all())
