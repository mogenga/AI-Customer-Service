# tests/test_kb_api.py
"""知识库录入页 /api/kb 路由集成:预览(dry-run+查重)→ 录入(pending)→ 检索(score);
五作业(建库/灌种子/挖矿/补向量化)经 /api/jobs 端到端(T12 迁移回归:五 POST 直调端点已删)。

httpx ASGITransport 同事件循环直挂 router(真 MySQL + 真 Milvus);embed/store 注入 fake 不出网。
挖矿要调真 LLM 的部分以 fake LLM 注入(monkeypatch,沿用 test_mine_qa 形态),不在出网射程。
"""
import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import delete as sa_delete
from sqlalchemy import select as sa_select

from app.api.routes_jobs import create_jobs_router
from app.api.routes_kb import create_kb_router
from app.core.config import Settings
from app.core.jobs import JobRunner, build_default_registry
from app.db.models import ConversationORM, KnowledgeChunkORM, MessageORM
from app.jobs import mine_qa
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from tests.test_jobs_api import poll
from tests.test_vectorize_job import FakeEmbedder

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield


def _stub_settings():
    """embed_dim=8 与 fake 向量/测试集合对齐;真实 1024 会让校验炸(同 T13 教训)。"""
    return Settings(_env_file=None, llm_base_url="https://x", llm_api_key="k", llm_model="m",
                    embed_api_key="sk-test", embed_dim=8, faq_top_k=3, embed_batch_size=4)


class DirectionalEmbedder:
    """「邮费/运费」与「发票」方向可分,其余单位向;query 与 content 共用分档保证可命中。"""

    async def aembed_documents(self, texts):
        out = []
        for t in texts:
            if "邮费" in t or "运费" in t:
                out.append([1.0, 0.0] + [0.0] * 6)
            elif "发票" in t:
                out.append([0.0, 1.0] + [0.0] * 6)
            else:
                out.append([0.0, 0.0, 1.0] + [0.0] * 5)
        return out


SAMPLE_MD = """# 手工知识

## 邮费政策

满 99 元包邮,未满收 8 元运费。

## 发票说明

下单时备注抬头,支持电子普票。
"""


@pytest.fixture
async def kb_client(session_factory, milvus_client):
    client, collection = milvus_client
    store = KnowledgeVectorStore(client, collection, dim=8)
    await store.ensure_collection()
    app = FastAPI()
    app.include_router(create_kb_router(
        session_factory, _stub_settings(), embedder=DirectionalEmbedder(), store=store,
    ))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        yield http, store


async def test_preview_flags_and_duplicate_marks(kb_client):
    http, _ = kb_client
    body = {"text": SAMPLE_MD, "content_type": "policy"}
    # 第一次预览:库里没有同指纹,无重复标记
    r1 = (await http.post("/api/kb/preview", json=body)).json()
    assert r1["flags"]["total"] == 2 and r1["flags"]["sections"] == 2
    assert r1["flags"]["duplicates"] == 0
    assert all(not m["duplicate"] for m in r1["chunks"])
    # 入库(不向量化,只落指纹)
    ins = (await http.post("/api/kb/entries", json={**body, "vectorize_after": False})).json()
    assert ins["inserted"] == 2
    # 同文再预览:指纹全撞,逐块标「重复」
    r2 = (await http.post("/api/kb/preview", json=body)).json()
    assert r2["flags"]["duplicates"] == 2
    assert all(m["duplicate"] for m in r2["chunks"])
    # 空正文 422
    assert (await http.post("/api/kb/preview", json={"text": "  "})).status_code == 422


async def test_entry_dedupe_then_vectorize_then_search_with_score(kb_client):
    http, store = kb_client
    body = {"text": SAMPLE_MD, "content_type": "policy", "vectorize_after": True}
    r = (await http.post("/api/kb/entries", json=body)).json()
    assert r["total"] == 2 and r["inserted"] == 2 and r["skipped"] == 0
    assert r["vectorized"] == 2                      # 顺手向量化
    # 同文再录:全跳过,不再向量化
    r2 = (await http.post("/api/kb/entries", json={**body, "vectorize_after": False})).json()
    assert r2["inserted"] == 0 and r2["skipped"] == 2 and r2["vectorized"] == 0
    # 检索自测:命中 + score(「发票」方向命中发票块)
    out = (await http.post("/api/kb/search", json={"query": "发票怎么开", "top_k": 3})).json()
    assert out["hits"] >= 1
    hit = next(h for h in out["results"] if "发票" in h["question"])
    assert 0 < hit["score"] <= 2 and hit["content_type"] == "policy"
    # 空查询 422
    assert (await http.post("/api/kb/search", json={"query": ""})).status_code == 422


async def test_stats_and_materials_and_mine_staging(kb_client):
    http, store = kb_client
    await http.post("/api/kb/entries", json={"text": SAMPLE_MD, "content_type": "policy",
                                             "vectorize_after": True})
    stats = (await http.get("/api/kb/stats")).json()
    assert stats["chunks"] == 2 and stats["done"] == 2 and stats["pending"] == 0
    assert stats["consistent"] is True and stats["milvus_count"] == 2

    materials = (await http.get("/api/kb/materials")).json()
    names = {m["name"]: m for m in materials}
    assert {"退货政策.md", "商品FAQ.md", "售后手册.md", "商品规格手册.md"} <= set(names)
    for m in materials:
        assert m["chunk_count"] > 0 and m["chars"] > 0 and m["sections"] > 0

    chunks = (await http.get("/api/kb/material_chunks",
                             params={"file": "data/knowledge/退货政策.md"})).json()
    assert chunks and all("answer" in c for c in chunks)
    assert (await http.get("/api/kb/material_chunks",
                           params={"file": "data/knowledge/不存在.md"})).status_code == 404

    assert (await http.get("/api/kb/mine/staging")).json() == []
    mine = (await http.get("/api/kb/mine/stats")).json()
    assert mine == {"extracted": 0, "kept": 0, "discarded": 0, "batches": 0}


# ── 五作业经 /api/jobs 端到端(T12 迁移回归:POST → 轮询 done → 断言效果)──


@pytest.fixture
async def jobs_kb_client(session_factory, milvus_client):
    """作业面客户端:build_default_registry 注入 fake embedder/store(同 kb_client 注入面)
    → JobRunner → 挂 /api/jobs;返回 (http, store) 供效果断言。"""
    client, collection = milvus_client
    store = KnowledgeVectorStore(client, collection, dim=8)
    await store.ensure_collection()
    registry = build_default_registry(session_factory, _stub_settings(),
                                      embedder=DirectionalEmbedder(), store=store)
    app = FastAPI()
    app.include_router(create_jobs_router(JobRunner(registry)))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        yield http, store


async def test_build_job_via_api(jobs_kb_client, session_factory):
    """一键建库:POST 拿 job_id → 轮询 done → 真 .md 全量切块入库 + fake 向量化,旧断言效果保持。"""
    http, store = jobs_kb_client
    r = await http.post("/api/jobs", json={"name": "build-knowledge",
                                           "params": {"rebuild": False}})
    assert r.status_code == 200
    job = await poll(http, r.json()["job_id"], timeout=60)
    assert job["status"] == "done" and job["error"] is None
    assert any("[phase-a]" in line for line in job["log"])  # 作业 print 进日志环
    async with session_factory() as s:
        rows = (await s.execute(sa_select(KnowledgeChunkORM))).scalars().all()
    assert len(rows) > 0                                   # chunks 落库(真文档语料)
    assert all(r.vectorize_status == "done" for r in rows)
    assert await store.count() == len(rows)                # 双写一致(fake embedder, 8 维测试集合)


async def test_seed_job_via_api(jobs_kb_client, session_factory):
    """灌种子对话:作业 done 后 seed-% 会话 6 段落库;收尾清理不污染共享库。"""
    http, _ = jobs_kb_client
    job_id = (await http.post("/api/jobs", json={"name": "seed-conversations"})).json()["job_id"]
    job = await poll(http, job_id)
    assert job["status"] == "done"
    assert any(line.startswith("[seed]") for line in job["log"])
    async with session_factory() as s:
        rows = (await s.execute(
            sa_select(ConversationORM).where(ConversationORM.user_id.like("seed-%"))
        )).scalars().all()
        assert len(rows) == 6
        # 收尾清理(seed-% 是演示命名空间,测试礼貌起见带走;作业自身幂等,重跑不堆积)
        await s.execute(sa_delete(MessageORM).where(MessageORM.conversation_id.in_([c.id for c in rows])))
        await s.execute(sa_delete(ConversationORM).where(ConversationORM.id.in_([c.id for c in rows])))
        await s.commit()


async def test_mine_job_via_api(jobs_kb_client, session_factory, monkeypatch):
    """挖知识:fake LLM 注入(extraction 同款注入面 + mine 的 fake 形态沿用 test_mine_qa)
    → 抽 QA → 暂存 → 去重 → 入库 → 向量化,stats 经 [return] 行进日志。"""
    http, store = jobs_kb_client
    async with session_factory() as s:
        c1, c2 = ConversationORM(user_id="it-u1"), ConversationORM(user_id="it-u2")
        s.add_all([c1, c2])
        await s.flush()
        s.add_all([
            MessageORM(conversation_id=c1.id, role="user", content="会员积分怎么算?"),
            MessageORM(conversation_id=c1.id, role="assistant", content="消费1元积1分,有效期12个月。"),
            MessageORM(conversation_id=c1.id, role="user", content="支付失败怎么办?"),
            MessageORM(conversation_id=c1.id, role="assistant", content="检查余额与限额,或换支付方式。"),
            MessageORM(conversation_id=c2.id, role="user", content="哈哈哈"),
            MessageORM(conversation_id=c2.id, role="assistant", content="亲,有什么可以帮您?"),
        ])
        await s.commit()
        seeded = {c1.id, c2.id}

    canned = (
        '[{"question": "会员积分怎么算?", "answer": "消费1元积1分。"},'
        ' {"question": "支付失败怎么办?", "answer": "换支付方式。"},'
        ' {"question": "会员积分怎么算?", "answer": "重复问法,应被丢弃。"}]'
    )

    class FakeLLM:
        async def ainvoke(self, prompt):
            class R:
                text = canned
            return R()

    monkeypatch.setattr(mine_qa, "get_chat_model", lambda settings, temperature=None: FakeLLM())
    real_load = mine_qa.load_conversations  # 只挖本测试 seed 的会话(共享库计数才可断言)

    async def load_seeded_only(session, min_user_turns: int = 1):
        return [c for c in await real_load(session, min_user_turns=min_user_turns)
                if c["conversation_id"] in seeded]

    monkeypatch.setattr(mine_qa, "load_conversations", load_seeded_only)
    monkeypatch.setattr(mine_qa, "get_embedder", lambda settings: FakeEmbedder())
    # mine_once 内部用 get_settings().embed_dim(1024)构造 Phase B deps,与 8 维 fake 不匹配——
    # 包装 run_phase_b 换入 8 维 deps 后调真实现(test_mine_qa 同款)
    async def fake_phase_b(deps, progress=None):
        return await run_phase_b(VectorizeDeps(
            session_factory=deps.session_factory, store=deps.store,
            embedder=FakeEmbedder(), dim=8, batch_size=deps.batch_size), progress)

    monkeypatch.setattr(mine_qa, "run_phase_b", fake_phase_b)

    job_id = (await http.post("/api/jobs", json={"name": "mine-qa"})).json()["job_id"]
    job = await poll(http, job_id, timeout=30)
    assert job["status"] == "done"
    ret = next(line for line in job["log"] if line.startswith("[return]"))  # stats 摘要可见
    assert "'conversations': 2" in ret and "'kept': 2" in ret and "'discarded': 1" in ret
    async with session_factory() as s:
        mined = (await s.execute(
            sa_select(KnowledgeChunkORM).where(KnowledgeChunkORM.content_type == "mined_qa")
        )).scalars().all()
        assert len(mined) == 2
        assert all(r.category == "对话挖掘" and r.vectorize_status == "done" for r in mined)
    assert await store.count() == 2
    # 收尾清理:本测试 seed 的 it- 会话不留在共享库(与 seed 测试同一自我清理标准)
    async with session_factory() as s:
        await s.execute(sa_delete(MessageORM).where(MessageORM.conversation_id.in_(seeded)))
        await s.execute(sa_delete(ConversationORM).where(ConversationORM.id.in_(seeded)))
        await s.commit()


async def test_vectorize_job_via_api(jobs_kb_client, session_factory):
    """补向量化:预置 pending 块 → vectorize 作业 → done 回标 + Milvus 落向量,stats 进 [return]。"""
    http, store = jobs_kb_client
    async with session_factory() as s:
        ids = await KnowledgeChunkRepo(s).insert_chunks([
            KnowledgeChunkORM(category="退货政策", questions="邮费是多少?", answer="满 99 元包邮。",
                              section_path="退货政策", content_type="policy", is_key_clause=0),
            KnowledgeChunkORM(category="退货政策", questions="发票怎么开?", answer="下单备注抬头。",
                              section_path="退货政策", content_type="policy", is_key_clause=0),
        ])
    job_id = (await http.post("/api/jobs", json={"name": "vectorize"})).json()["job_id"]
    job = await poll(http, job_id)
    assert job["status"] == "done"
    assert "[return] {'vectorized': 2," in next(
        line for line in job["log"] if line.startswith("[return]"))
    async with session_factory() as s:
        rows = await KnowledgeChunkRepo(s).get_by_ids(ids)
        assert all(r.vectorize_status == "done" and r.vector_id == str(r.id) for r in rows)
    assert await store.count() == 2


async def test_kb_post_endpoints_removed(session_factory):
    """五 POST 直调端点删除(spec §7「不留第二入口」);GET /materials 保留(评审已定)。"""
    app = FastAPI()
    app.include_router(create_kb_router(session_factory, _stub_settings()))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        for path in ("/api/kb/build", "/api/kb/rebuild", "/api/kb/mine/seed",
                     "/api/kb/mine/run", "/api/kb/vectorize"):
            r = await http.post(path)
            assert r.status_code in (404, 405), f"{path} 未删除(status={r.status_code})"
        assert (await http.get("/api/kb/materials")).status_code == 200
