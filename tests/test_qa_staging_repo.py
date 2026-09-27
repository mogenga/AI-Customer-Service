# tests/test_qa_staging_repo.py
"""qa_extraction_staging 仓:批量插/拉 extracted/置 kept discarded/清空。"""
import pytest

from app.repositories.qa_staging import QaStagingRepo

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield


async def test_insert_fetch_mark_flow(session_factory):
    async with session_factory() as s:
        repo = QaStagingRepo(s)
        await repo.insert_extracted("b1", "conv-1", [("会员积分怎么攒?", "消费1元积1分。")])
        await repo.insert_extracted("b1", "conv-2", [("改收货地址", "已改。"), ("今天天气好", "哈哈")])
        rows = await repo.fetch_extracted()
        assert len(rows) == 3 and all(r.status == "extracted" for r in rows)
        assert {r.batch_no for r in rows} == {"b1"}

        keep_ids = [r.id for r in rows if "积分" in r.question]
        drop_ids = [r.id for r in rows if r.id not in keep_ids]
        await repo.mark(keep_ids, "kept")
        await repo.mark(drop_ids, "discarded")
        assert await repo.fetch_extracted() == []
        kept = await repo.fetch_by_status("kept")
        assert len(kept) == 1 and "积分" in kept[0].question


async def test_insert_extracted_rejects_dict_pairs(session_factory):
    async with session_factory() as s:
        repo = QaStagingRepo(s)
        with pytest.raises(TypeError, match="元组列表"):
            await repo.insert_extracted("b3", "c1", [{"question": "q", "answer": "a"}])
        # 卫语句在 add_all 之前 raise,零写入(dict 裸解包会静默写成 question="question")
        assert await repo.fetch_extracted() == []


async def test_clear(session_factory):
    async with session_factory() as s:
        repo = QaStagingRepo(s)
        await repo.insert_extracted("b2", "c1", [("q1", "a1"), ("q2", "a2")])
        rows = await repo.fetch_extracted()
        await repo.mark([rows[0].id], "kept")
        await repo.clear()
        assert await repo.fetch_by_status("kept") == []
        assert await repo.fetch_extracted() == []
