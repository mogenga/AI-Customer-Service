# tests/test_vectorize_job.py
"""Phase B 共享向量化循环:批处理/回填/中断续跑(embed 用 fake,不出网)。"""
import pytest

from app.db.models import KnowledgeChunkORM
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.repositories.knowledge_chunks import KnowledgeChunkRepo

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield


def fake_vec(seed: str, dim: int = 8) -> list[float]:
    h = abs(hash(seed)) % 1000
    return [(h % 97) / 97 + seed.count("a") * 0.01] * dim


class FakeEmbedder:
    """确定性 fake:同文本同向量;可注入第 N 批后抛异常模拟中断。"""

    def __init__(self, fail_after_batch: int | None = None):
        self.calls = 0
        self.fail_after_batch = fail_after_batch

    async def aembed_documents(self, texts):
        self.calls += 1
        if self.fail_after_batch is not None and self.calls > self.fail_after_batch:
            raise RuntimeError("模拟建库中断")
        return [fake_vec(t) for t in texts]


async def seed_chunks(session_factory, n=5):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        rows = [KnowledgeChunkORM(category="退货政策", questions=f"节{i}", answer=f"内容{i}。内容{i}补充。",
                                  section_path="退货政策", content_type="policy", is_key_clause=0)
                for i in range(n)]
        return await repo.insert_chunks(rows)


class RecordingStore:
    """FakeStore 形态(记录 upsert_full 调用供断言),写入透传真 store:不绕过真 Milvus。"""

    def __init__(self, real):
        self._real = real
        self.calls = []

    async def upsert_full(self, ids, texts, vectors, categories):
        self.calls.append({"ids": ids, "texts": texts, "vectors": vectors,
                           "categories": categories})
        await self._real.upsert_full(ids, texts, vectors, categories)

    def __getattr__(self, name):
        return getattr(self._real, name)


async def test_phase_b_completes_and_backfills(session_factory, milvus_client):
    client, collection = milvus_client
    ids = await seed_chunks(session_factory, 5)
    store = KnowledgeVectorStore(client, collection, dim=8)
    await store.ensure_collection()
    recorder = RecordingStore(store)
    deps = VectorizeDeps(session_factory=session_factory, store=recorder, embedder=FakeEmbedder(),
                         dim=8, batch_size=2)
    done = await run_phase_b(deps)
    assert done == 5
    # 写路径形态钉:upsert_full 收到的是 build_vector_text 产物 + 各 chunk 的 category
    assert recorder.calls and all(len(c["ids"]) == len(c["texts"]) == len(c["vectors"])
                                  == len(c["categories"]) for c in recorder.calls)
    assert recorder.calls[0]["texts"][0] == "退货政策\n节0\n内容0。内容0补充。"
    assert all(c == "退货政策" for c in recorder.calls[0]["categories"])
    async with session_factory() as s:
        rows = await KnowledgeChunkRepo(s).get_by_ids(ids)
        assert all(r.vectorize_status == "done" and r.vector_id == str(r.id) for r in rows)
    assert await store.count() == 5


async def test_phase_b_resume_after_interruption(session_factory, milvus_client):
    """验收 2 的自动化形态:第一批成功后人为中断,重跑捡起剩余 pending,无重复向量。"""
    client, collection = milvus_client
    ids = await seed_chunks(session_factory, 5)
    store = KnowledgeVectorStore(client, collection, dim=8)
    await store.ensure_collection()
    breaker = FakeEmbedder(fail_after_batch=1)
    deps = VectorizeDeps(session_factory=session_factory, store=store, embedder=breaker,
                         dim=8, batch_size=2)
    with pytest.raises(RuntimeError, match="中断"):
        await run_phase_b(deps)
    async with session_factory() as s:
        partial = await KnowledgeChunkRepo(s).get_by_ids(ids)
        assert sum(r.vectorize_status == "done" for r in partial) == 2   # 只完成第一批

    deps2 = VectorizeDeps(session_factory=session_factory, store=store, embedder=FakeEmbedder(),
                          dim=8, batch_size=2)
    done = await run_phase_b(deps2)          # 换新 embedder 重跑:捡起剩余 3 条 pending
    assert done == 3
    assert await store.count() == 5                 # 无重复行
    async with session_factory() as s:
        rows = await KnowledgeChunkRepo(s).get_by_ids(ids)
        assert all(r.vectorize_status == "done" for r in rows)
