# app/repositories/qa_staging.py
"""qa_extraction_staging 仓:分批抽取的中转暂存。"""
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import QaStagingORM

__all__ = ["QaStagingRepo"]


class QaStagingRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def insert_extracted(self, batch_no: str, source_ref: str, pairs: list[tuple[str, str]]) -> int:
        """一批问答对入暂存(extracted);返回写入条数。"""
        if not pairs:  # 空输入早返回,与 insert_chunks 一致
            return 0
        if not isinstance(pairs[0], tuple):
            # 项目无静态检查器,type hint 防不住 dict 裸解包成键名(add_all 会静默写成 question="question"),入口即拒。
            raise TypeError(f"pairs 须为 (question, answer) 元组列表,收到 {type(pairs[0]).__name__};调用方先转 [(p['question'], p['answer']) for p in pairs]")
        self.session.add_all([
            QaStagingORM(batch_no=batch_no, source_ref=source_ref, question=q, answer=a)
            for q, a in pairs
        ])
        await self.session.commit()
        return len(pairs)

    async def fetch_extracted(self) -> list[QaStagingORM]:
        result = await self.session.execute(
            select(QaStagingORM).where(QaStagingORM.status == "extracted").order_by(QaStagingORM.id.asc())
        )
        return list(result.scalars().all())

    async def fetch_by_status(self, status: str) -> list[QaStagingORM]:
        result = await self.session.execute(
            select(QaStagingORM).where(QaStagingORM.status == status).order_by(QaStagingORM.id.asc())
        )
        return list(result.scalars().all())

    async def mark(self, ids: list[int], status: str) -> None:
        if not ids:
            return
        await self.session.execute(
            update(QaStagingORM).where(QaStagingORM.id.in_(ids)).values(status=status)
        )
        await self.session.commit()

    async def clear(self) -> None:
        await self.session.execute(delete(QaStagingORM))
        await self.session.commit()
