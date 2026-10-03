# tests/test_build_knowledge.py
"""建库 Phase A:解析 data/knowledge → 三元组幂等入库 → 串链;重跑不重复。"""
from pathlib import Path

import pytest
from sqlalchemy import select

from app.db.models import KnowledgeChunkORM
from app.jobs import build_knowledge
from app.jobs.vectorize import VectorizeDeps
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from tests.test_vectorize_job import FakeEmbedder

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield

DATA = Path(__file__).resolve().parents[1] / "data" / "knowledge"


async def test_phase_a_parses_and_links(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        n = await build_knowledge.phase_a(session_factory, data_dir=DATA)
        assert n > 0
        rows = await repo.pending_batch(limit=1000)
        assert any("退换货运费承担" == r.questions for r in rows)     # 验收 1 靶子在库(退货政策.md 退换货运费承担节)
        assert any("运费怎么算" == r.questions for r in rows)         # FAQ 侧靶子同钉(商品FAQ.md)
        assert any(r.content_type == "faq" for r in rows)
        linked = [r for r in rows if r.prev_chunk_id or r.next_chunk_id]
        assert linked, "同文档多块应串链"


async def test_phase_a_rerun_no_duplicates(session_factory):
    n1 = await build_knowledge.phase_a(session_factory, data_dir=DATA)
    n2 = await build_knowledge.phase_a(session_factory, data_dir=DATA)
    assert n2 == 0                                                   # 三元组查重全跳过
    async with session_factory() as s:
        rows = await KnowledgeChunkRepo(s).pending_batch(limit=1000)
        assert len(rows) == n1


async def test_full_build_end_to_end(session_factory, milvus_client):
    client, collection = milvus_client
    store = KnowledgeVectorStore(client, collection, dim=8)
    await build_knowledge.main(data_dir=DATA, rebuild=False,
                               deps_for_test=VectorizeDeps(
                                   session_factory=session_factory, store=store,
                                   embedder=FakeEmbedder(), dim=8, batch_size=4))
    assert await store.count() > 0


async def test_rebuild_clears_and_rebuilds(session_factory, milvus_client):
    client, collection = milvus_client
    store = KnowledgeVectorStore(client, collection, dim=8)
    await build_knowledge.main(data_dir=DATA, rebuild=False,
                               deps_for_test=VectorizeDeps(
                                   session_factory=session_factory, store=store,
                                   embedder=FakeEmbedder(), dim=8, batch_size=4))
    count_before = await store.count()
    async with session_factory() as s:
        # 评审指令原提 repo.pending_batch,但 main() 跑完后全表 done、pending_batch 必返 [],
        # 故直接 select 全量 id(评审笔误,语义不变:比对 DELETE 前后的主键集合)
        ids_before = list((await s.execute(select(KnowledgeChunkORM.id))).scalars().all())
    await build_knowledge.main(data_dir=DATA, rebuild=True,
                               deps_for_test=VectorizeDeps(
                                   session_factory=session_factory, store=store,
                                   embedder=FakeEmbedder(), dim=8, batch_size=4))
    async with session_factory() as s:
        ids_after = list((await s.execute(select(KnowledgeChunkORM.id))).scalars().all())
    # DELETE 非 TRUNCATE:AUTO_INCREMENT 续号,重建后主键全新(这正是仓选 DELETE 的原因,断言稳定)
    assert set(ids_after) != set(ids_before)
    assert len(ids_after) == len(ids_before)
    assert await store.count() == count_before                       # 清了重建,数量一致


async def test_rebuild_fail_fast_on_missing_data_dir(session_factory, milvus_client):
    """评审 Important#1 钉子:--rebuild --data-dir <typo> 必须在清库之前炸,两库分毫不动。"""
    client, collection = milvus_client
    store = KnowledgeVectorStore(client, collection, dim=8)
    await build_knowledge.main(data_dir=DATA, rebuild=False,
                               deps_for_test=VectorizeDeps(
                                   session_factory=session_factory, store=store,
                                   embedder=FakeEmbedder(), dim=8, batch_size=4))
    count_before = await store.count()
    with pytest.raises(FileNotFoundError, match="知识目录"):
        await build_knowledge.main(data_dir=Path("definitely/not/here"), rebuild=True,
                                   deps_for_test=VectorizeDeps(
                                       session_factory=session_factory, store=store,
                                       embedder=FakeEmbedder(), dim=8, batch_size=4))
    assert await store.count() == count_before   # count() 还能查且值不变 ⇒ 集合没被 drop、表没被清


async def test_resume_after_upsert_failure_no_duplicates(session_factory, milvus_client):
    """T9 评审补强:中断点在 upsert 之后 backfill 之前——重跑时同 pk 重新 upsert,
    count() 才是真正的重复检测器(前两个中断形态测不到 upsert 幂等)。"""
    client, collection = milvus_client
    # 先正常入库 pending
    async with session_factory() as s:
        rows = [KnowledgeChunkORM(category="退货政策", questions=f"问{i}", answer=f"答{i}。",
                                  section_path="退货政策", content_type="policy", is_key_clause=0)
                for i in range(3)]
        ids_seed = await KnowledgeChunkRepo(s).insert_chunks(rows)
    store = KnowledgeVectorStore(client, collection, dim=8)
    await store.ensure_collection()

    class ExplodingStore:
        """upsert 真写 Milvus 后立刻抛——模拟「Milvus 写完、MySQL 回填前崩」。

        注:计划原稿「第一次放行,之后抛」与自身断言矛盾——首批 upsert 放行后
        backfill 照常提交(2 条 done),重跑只剩 1 条 pending,凑不出 n==3;
        「真写后抛」才让全部 3 条保持 pending 且向量已落 Milvus,重跑同 pk
        重 upsert,n==3 与 count()==3 同时钉住 upsert 幂等。
        """
        def __init__(self, real):
            self._real = real
            self.calls = 0

        async def upsert(self, ids, vectors):
            self.calls += 1
            await self._real.upsert(ids, vectors)   # 先真写:向量已落 Milvus,回填未做
            raise RuntimeError("模拟回填前中断")     # 写完即崩:backfill 不执行,行仍 pending

        def __getattr__(self, name):
            return getattr(self._real, name)

    exploding = ExplodingStore(store)
    deps = VectorizeDeps(session_factory=session_factory, store=exploding, embedder=FakeEmbedder(),
                         dim=8, batch_size=2)
    with pytest.raises(RuntimeError, match="中断"):
        await build_knowledge.run_phase_b_quiet(deps)
    # 重跑(真 store):捡起全部 3 条 pending,同 pk 重 upsert,无重复
    deps2 = VectorizeDeps(session_factory=session_factory, store=store, embedder=FakeEmbedder(),
                          dim=8, batch_size=2)
    n = await build_knowledge.run_phase_b_quiet(deps2)
    assert n == 3
    assert await store.count() == 3


async def test_manual_doc_table_chunk_shape(session_factory):
    """真实数据形态钉子(ch04 重钉新语料):售后手册「常见问题处理时限」12 行表格——

    当前 327 字 < 500,整体恰 1 块;表格切块(表头复制)的拆多块行为由 chunker 单测
    用合成长表覆盖。这里钉文档形态:节存在 / 表头完整 / 12 行不丢,改文档动到这三点即红。
    """
    from app.knowledge.chunker import chunk_document
    doc = (DATA / "售后手册.md").read_text(encoding="utf-8")
    table_chunks = [c for c in chunk_document(doc, content_type="manual")
                    if c.questions == "常见问题处理时限"]
    assert len(table_chunks) == 1, "表长超 500 会拆块,形态变了须同步重钉"
    answer = table_chunks[0].answer
    assert answer.startswith("| 问题类型 | 首次响应 | 处理时限 |")     # 表头识别为表格块
    assert "| 退款 | 2 小时 | 3 个工作日 |" in answer                # 首行在
    assert "| 其他 | 4 小时 | 7 个工作日 |" in answer                # 末行在(12 行不丢)
