# app/repositories/faith_cases.py
"""编造个案台账(ch04):报告会被重跑覆盖,个案的处置状态要跨轮长期管理。

一题一行(uk_eval_id):再判不新增行,快照更新成最近一次、seen_count+1;
已解决/无需解决又被判出 → 复发,状态退回「未解决」、resolution 清空、resolved_at 保留。

upsert_case 是 SELECT-再-写,非原子;并发同 eval_id 会撞 uk_eval_id 抛 IntegrityError(可见、不损坏)。
假设调用方串行(JobRunner 串行 + 评估脚本逐题),演示规模接受。
"""
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import FaithCaseORM

__all__ = ["FaithCasesRepo"]


class FaithCasesRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def upsert_case(self, *, eval_id: str, bucket: str, query: str,
                          strategy: str, answer: str, reason: str,
                          citations: list[dict] | None, judge_model: str | None) -> tuple[int, bool]:
        """返回 (行 id, 是否复发)。复发 = 该题已被处置(已解决/无需解决)又被判出。"""
        row = (await self.session.execute(
            select(FaithCaseORM).where(FaithCaseORM.eval_id == eval_id))).scalar_one_or_none()
        recurred = row is not None and row.status != "未解决"
        if row is None:
            row = FaithCaseORM(eval_id=eval_id, bucket=bucket, query=query, strategy=strategy,
                               answer=answer, reason=reason, citations=citations,
                               judge_model=judge_model, status="未解决", seen_count=1)
            self.session.add(row)
        else:
            row.bucket, row.query, row.strategy = bucket, query, strategy
            row.answer, row.reason, row.citations = answer, reason, citations
            row.judge_model = judge_model
            row.seen_count += 1
            # DDL 无 ON UPDATE,刷新得显式写;SQL 表达式:flush 后属性过期,同 session 直读需先 refresh
            row.last_seen_at = func.now()
            if recurred:
                row.status = "未解决"           # 复发退回待处理;resolved_at 保留作复发标记
                row.resolution = None
        await self.session.commit()
        return int(row.id), recurred

    async def list_page(self, *, status: str | None = None, page: int = 1,
                        page_size: int = 10) -> tuple[list[FaithCaseORM], int]:
        """按 status 过滤的分页列表 + 满足条件的总数(页签角标用)。"""
        stmt = select(FaithCaseORM).order_by(
            FaithCaseORM.last_seen_at.desc(), FaithCaseORM.id.desc())
        count_stmt = select(func.count()).select_from(FaithCaseORM)
        if status:
            stmt = stmt.where(FaithCaseORM.status == status)
            count_stmt = count_stmt.where(FaithCaseORM.status == status)
        total = (await self.session.execute(count_stmt)).scalar_one()
        rows = (await self.session.execute(
            stmt.offset((page - 1) * page_size).limit(page_size))).scalars().all()
        return list(rows), total

    async def set_resolution(self, case_id: int, status: str, resolution: str) -> bool:
        """人工处置:标已解决/无需解决并留说明;行不存在返回 False(空串校验在 API 层)。"""
        row = (await self.session.execute(
            select(FaithCaseORM).where(FaithCaseORM.id == case_id))).scalar_one_or_none()
        if row is None:
            return False
        # SQL 表达式:flush 后属性过期,同 session 直读需先 refresh
        row.status, row.resolution, row.resolved_at = status, resolution, func.now()
        await self.session.commit()
        return True

    async def stats(self) -> dict:
        """台账页 KPI:各状态计数 + 累计行数 + 累计被判次数(同一题重判也累计)。"""
        rows = (await self.session.execute(select(FaithCaseORM))).scalars().all()
        by_status = {"未解决": 0, "已解决": 0, "无需解决": 0}
        for r in rows:
            by_status[r.status] += 1
        return {**by_status, "total_cases": len(rows),
                "total_seen": sum(r.seen_count for r in rows)}
