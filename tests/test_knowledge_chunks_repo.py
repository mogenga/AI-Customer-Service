# tests/test_knowledge_chunks_repo.py
"""knowledge_chunks 仓:插入/查重/捞 pending/回填置 done/串链;真 MySQL。"""
import pytest

from app.knowledge.texts import normalize_text
from app.db.models import KnowledgeChunkORM
from app.repositories.knowledge_chunks import KnowledgeChunkRepo

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield


def row(**kw) -> KnowledgeChunkORM:
    base = dict(category="退货政策", questions="邮费政策", answer="包邮说明。",
                section_path="退货政策 > 邮费政策", content_type="policy",
                is_key_clause=0, vectorize_status="pending")
    base.update(kw)
    return KnowledgeChunkORM(**base)


async def test_insert_returns_ids_and_pending(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        ids = await repo.insert_chunks([row(), row(answer="第二条。")])
        assert len(ids) == 2 and ids[0] < ids[1]
        pending = await repo.pending_batch(limit=10)
        assert [p.id for p in pending] == ids
        assert all(p.vectorize_status == "pending" and p.vector_id is None for p in pending)


async def test_triple_dedupe(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        await repo.insert_chunks([row()])
        triples = await repo.load_all_triples()
        key = (normalize_text("退货政策"), normalize_text("邮费政策"), normalize_text("包邮说明。"))
        assert key in triples


async def test_backfill_done_sets_done_and_drops_from_pending(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        ids = await repo.insert_chunks([row(), row(answer="第二条。")])
        await repo.backfill_done([(ids[0], str(ids[0])), (ids[1], str(ids[1]))])
        got = await repo.get_by_ids(ids)
        assert all(g.vectorize_status == "done" and g.vector_id == str(g.id) for g in got)
        assert await repo.pending_batch(limit=10) == []      # done 不再被捞起


async def test_backfill_only_pending_to_done(session_factory):
    """卫语句钉子:二次回填异值须是 no-op——只允许 pending→done 单向迁移,防重跑覆写。"""
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        (chunk_id,) = await repo.insert_chunks([row()])
        await repo.backfill_done([(chunk_id, "x")])
        await repo.backfill_done([(chunk_id, "y")])
        assert (await repo.get_by_ids([chunk_id]))[0].vector_id == "x"


async def test_get_by_ids_preserves_given_order_and_missing_filtered(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        ids = await repo.insert_chunks([row(answer="A。"), row(answer="B。"), row(answer="C。")])
        got = await repo.get_by_ids([ids[2], ids[0], 999999])
        assert [g.id for g in got] == [ids[2], ids[0]]       # 按 given 序,缺行滤掉


async def test_link_neighbors(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        ids = await repo.insert_chunks([row(answer="一。"), row(answer="二。"), row(answer="三。")])
        await repo.link_neighbors(ids)
        got = await repo.get_by_ids(ids)
        assert got[0].prev_chunk_id is None and got[0].next_chunk_id == ids[1]
        assert got[1].prev_chunk_id == ids[0] and got[1].next_chunk_id == ids[2]
        assert got[2].prev_chunk_id == ids[1] and got[2].next_chunk_id is None


async def test_delete_by_ids_removes_only_given(session_factory):
    """按 id 删精确命中(审核回滚用);空列表 no-op 不报错。"""
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        ids = await repo.insert_chunks([row(answer="A。"), row(answer="B。"), row(answer="C。")])
        await repo.delete_by_ids([ids[0], ids[2]])
        remaining = await repo.list_all()
        await repo.delete_by_ids([])                          # no-op
    assert [r.id for r in remaining] == [ids[1]]


async def test_delete_all_for_rebuild(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        ids = await repo.insert_chunks([row(), row(answer="二。")])
        await repo.link_neighbors(ids)
        await repo.delete_all()
        assert await repo.pending_batch(limit=10) == []
        assert await repo.load_all_triples() == set()        # 无视状态全删,done/pending 一并清
