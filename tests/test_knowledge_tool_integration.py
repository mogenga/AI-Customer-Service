# tests/test_knowledge_tool_integration.py
"""在线链路集成:种子数据进 MySQL+Milvus(fake 向量)→ query_faq 真回查拼装。"""
import json

import pytest

from app.core.config import Settings
from app.db.models import KnowledgeChunkORM
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from app.tools.knowledge import make_query_faq

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield


def _stub_settings():
    """embed_dim 必须 =8 与 fake 向量/store 对齐;真实 get_settings() 的 1024 会让校验炸(评审缺陷5)。"""
    return Settings(_env_file=None, llm_base_url="https://x", llm_api_key="k", llm_model="m",
                    embed_api_key="sk-test", embed_dim=8, faq_top_k=3)


async def test_query_faq_end_to_end(session_factory, milvus_client):
    client, collection = milvus_client
    settings = _stub_settings()
    store = KnowledgeVectorStore(client, collection, dim=8)
    await store.ensure_collection()
    async with session_factory() as s:
        ids = await KnowledgeChunkRepo(s).insert_chunks([
            KnowledgeChunkORM(category="退货政策", questions="邮费政策", answer="满99包邮,未满8元。",
                              content_type="policy", is_key_clause=0),
            KnowledgeChunkORM(category="商品FAQ", questions="怎么开发票?", answer="备注抬头。",
                              content_type="faq", is_key_clause=0),
        ])
    # 手工 upsert_full:让「邮费」类查询向量命中第一条(v2 schema 需全字段,text 进 BM25 索引)。
    # 向量方向须随条目变化(T8 教训):[0.9]*8 与 [0.1]*8 平行,COSINE 相似度恒 1.0,排序退化任意序
    await store.upsert_full([ids[0], ids[1]],
                            ["退货政策\n邮费政策\n满99包邮,未满8元。", "商品FAQ\n怎么开发票?\n备注抬头。"],
                            [[0.9, 0.1] + [0.0] * 6, [0.1, 0.9] + [0.0] * 6],
                            ["退货政策", "商品FAQ"])

    class QueryAwareEmbedder:
        async def aembed_documents(self, texts):
            return [[0.9, 0.1] + [0.0] * 6 if "邮费" in t else [0.1, 0.9] + [0.0] * 6 for t in texts]

    tool = make_query_faq(session_factory, settings, embedder=QueryAwareEmbedder(), store=store)
    out = json.loads(await tool.ainvoke({"keyword": "邮费多少钱"}))
    assert len(out["results"]) == 2   # top_k=3 内 2 个 Milvus 命中都该在 MySQL 物化,缺行滤掉不打折
    assert out["results"] and out["results"][0]["answer"].startswith("满99包邮")
