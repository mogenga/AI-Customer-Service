# app/repositories/knowledge_chunks.py
"""knowledge_chunks 仓:权威源侧数据语义。只说 SQL 不说业务。"""
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import KnowledgeChunkORM
from app.knowledge.texts import normalize_text, split_questions

__all__ = ["KnowledgeChunkRepo"]


class KnowledgeChunkRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def insert_chunks(self, rows: list[KnowledgeChunkORM]) -> list[int]:
        """批量插入(调用方保证已过三元组查重);返回与顺序一致的 id 列表。"""
        if not rows:
            return []
        self.session.add_all(rows)
        await self.session.flush()          # 拿 id 后本仓提交(仓方法自带提交,与 messages/tickets 同约定;跨 session 捞 pending 依赖已提交数据)
        await self.session.commit()
        return [r.id for r in rows]

    async def load_all_triples(self) -> set[tuple[str, str, str]]:
        """全表归一化三元组,内存比对(演示库规模几十~几百行,不写 SQL 端归一化)。"""
        result = await self.session.execute(select(KnowledgeChunkORM))
        return {
            (normalize_text(r.category), normalize_text(r.questions), normalize_text(r.answer))
            for r in result.scalars().all()
        }

    async def pending_batch(self, limit: int) -> list[KnowledgeChunkORM]:
        result = await self.session.execute(
            select(KnowledgeChunkORM)
            .where(KnowledgeChunkORM.vectorize_status == "pending")
            .order_by(KnowledgeChunkORM.id.asc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def backfill_done(self, id_vector_pairs: list[tuple[int, str]]) -> None:
        """回填 vector_id 并置 done——单事务;done 蕴含 Milvus 已写入(调用方保证顺序)。"""
        for chunk_id, vector_id in id_vector_pairs:
            await self.session.execute(
                update(KnowledgeChunkORM)
                .where(KnowledgeChunkORM.id == chunk_id, KnowledgeChunkORM.vectorize_status == "pending")
                .values(vector_id=vector_id, vectorize_status="done")
            )
        await self.session.commit()

    async def get_by_ids(self, ids: list[int]) -> list[KnowledgeChunkORM]:
        """按给定顺序返回存在的行,缺行滤掉(在线回查序 = Milvus 相似度序)。"""
        if not ids:
            return []
        result = await self.session.execute(
            select(KnowledgeChunkORM).where(KnowledgeChunkORM.id.in_(ids))
        )
        found = {r.id: r for r in result.scalars().all()}
        return [found[i] for i in ids if i in found]

    async def load_all_questions_lines(self) -> set[str]:
        """全部已存行的 questions 按行拆分的归一化问法集合(挖矿去重匹配目标,spec §6.4)。"""
        result = await self.session.execute(select(KnowledgeChunkORM.questions))
        return {
            normalize_text(q) for (questions,) in result.all() for q in split_questions(questions)
        }

    async def link_neighbors(self, ordered_ids: list[int]) -> None:
        """同一文档内按产出顺序串 prev/next(逐对 UPDATE,演示库规模可接受)。"""
        for left, right in zip(ordered_ids, ordered_ids[1:]):
            await self.session.execute(
                update(KnowledgeChunkORM).where(KnowledgeChunkORM.id == left).values(next_chunk_id=right)
            )
            await self.session.execute(
                update(KnowledgeChunkORM).where(KnowledgeChunkORM.id == right).values(prev_chunk_id=left)
            )
        await self.session.commit()

    async def list_all(self, limit: int = 2000) -> list[KnowledgeChunkORM]:
        """管理页(/kb)全量列出,按 id 升序(演示库规模,一次拿全)。"""
        result = await self.session.execute(
            select(KnowledgeChunkORM).order_by(KnowledgeChunkORM.id.asc()).limit(limit)
        )
        return list(result.scalars().all())

    async def delete_by_ids(self, ids: list[int]) -> None:
        """按 id 删除(ch09 审核回滚:向量化失败时撤掉本次插入的 pending 块);空列表 no-op。"""
        if not ids:
            return
        await self.session.execute(delete(KnowledgeChunkORM).where(KnowledgeChunkORM.id.in_(ids)))
        await self.session.commit()

    async def delete_all(self) -> None:
        """--rebuild 用:DELETE 清空(TRUNCATE 会撞 prev/next 自引用外键)。"""
        await self.session.execute(delete(KnowledgeChunkORM))
        await self.session.commit()
