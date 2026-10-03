# tests/test_kb_api.py
"""知识库录入页 /api/kb 路由集成:预览(dry-run+查重)→ 录入(pending)→ 向量化 → 检索(score)。

httpx ASGITransport 同事件循环直挂 router(真 MySQL + 真 Milvus);embed/store 注入 fake 不出网。
挖矿的 run/seed 要调真 LLM,不在测试射程;staging/stats 只读端点纳入。
"""
import httpx
import pytest
from fastapi import FastAPI

from app.api.routes_kb import create_kb_router
from app.core.config import Settings
from app.knowledge.milvus_store import KnowledgeVectorStore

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
