# tests/test_kb_api.py
"""知识库录入页 /api/kb 路由集成:手工录入(pending)→ 补 Pending 向量化 → 检索自测 → 材料分组。

httpx ASGITransport 同事件循环直挂 router(真 MySQL + 真 Milvus);embed/store 注入 fake 不出网。
"""
import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import select as sa_select

from app.api.routes_kb import create_kb_router
from app.core.config import Settings
from app.db.models import KnowledgeChunkORM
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
    """「邮费」与「发票」方向可分,其余单位向;query 与 content 共用此分档保证可命中。"""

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


async def test_manual_entry_then_vectorize_then_search(kb_client):
    http, store = kb_client
    # ① 手工录入 → pending
    r = await http.post("/api/kb/entries", json={
        "category": "手工知识", "questions": "邮费是多少?\n运费怎么算?",
        "answer": "满 99 元包邮,未满收 8 元。", "content_type": "manual",
    })
    assert r.status_code == 200 and r.json()["vectorize_status"] == "pending"
    # ② 检索自测:pending 不在向量库 → 无命中(空 query 拒绝顺带钉)
    assert (await http.post("/api/kb/search", json={"query": ""})).status_code == 422
    r = await http.post("/api/kb/search", json={"query": "邮费是多少"})
    assert r.status_code == 200 and r.json()["hits"] == 0
    # ③ 补 Pending 向量化 → done + 回填
    r = await http.post("/api/kb/vectorize")
    assert r.status_code == 200 and r.json()["vectorized"] == 1
    # ④ 检索自测:同问法现在命中,且回显三字段
    r = await http.post("/api/kb/search", json={"query": "邮费是多少"})
    body = r.json()
    assert body["hits"] == 1
    hit = body["results"][0]
    assert hit["question"].startswith("邮费是多少") and "99" in hit["answer"]
    assert hit["vectorize_status"] == "done" and hit["category"] == "手工知识"


async def test_materials_grouping_and_chunk_filter(kb_client):
    http, store = kb_client
    for payload in (
        {"category": "商品FAQ", "questions": "怎么开发票?", "answer": "备注抬头。", "content_type": "faq",
         "section_path": "商品FAQ > 退换货"},
        {"category": "商品FAQ", "questions": "多久发货?", "answer": "48 小时。", "content_type": "faq",
         "section_path": "商品FAQ > 发货"},
        {"category": "手工知识", "questions": "会员积分?", "answer": "1 元 1 分。", "content_type": "manual",
         "section_path": "手工知识"},
    ):
        assert (await http.post("/api/kb/entries", json=payload)).status_code == 200

    materials = (await http.get("/api/kb/materials")).json()
    by_key = {m["key"]: m for m in materials}
    assert by_key["faq:商品FAQ"]["chunk_count"] == 2
    assert by_key["manual:手工知识"]["chunk_count"] == 1
    assert all(m["pending"] == m["chunk_count"] and m["done"] == 0 for m in materials)

    chunks = (await http.get("/api/kb/chunks", params={"content_type": "faq", "root": "商品FAQ"})).json()
    assert [c["questions"] for c in chunks] == ["怎么开发票?", "多久发货?"]


async def test_blank_fields_rejected(kb_client):
    http, _ = kb_client
    r = await http.post("/api/kb/entries", json={"category": "  ", "questions": "q", "answer": "a"})
    assert r.status_code == 422
