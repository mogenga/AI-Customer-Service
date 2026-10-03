# tests/test_knowledge_tool_integration.py
"""在线链路集成(v2):真 SiliconFlow embed+rerank + 真 MySQL + 真 Milvus(v2 schema)→ query_faq 全链路。

取舍:改写模型注入 fake(按问法查表返回固定 normalized/synonyms)——真链路要验证的是检索
侧接线稳定性,不掺 LLM 改写的随机性;rerank_refusal_threshold 置 0——真实分数分布未校准
(T13/T16),占位 0.3 会把真命中误闸成拒答。闸/落池语义由单测 fake 钉死
(test_tools_knowledge),真链路不跑闸用例。
"""
import json

import pytest
from langchain_core.messages import AIMessage

from app.core.config import get_settings
from app.db.models import KnowledgeChunkORM
from app.knowledge.embeddings import embed_texts, get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.texts import build_vector_text
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from app.tools.knowledge import make_query_faq

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield


class FixedRewriter:
    """固定改写(不走真 LLM):按问法查表返回 (normalized, synonyms),未知问法回原话。"""

    _TABLE = {
        "邮费多少钱": ("邮费是多少", ["运费怎么算"]),
        "发票": ("怎么开发票", ["开发票流程"]),
    }

    async def ainvoke(self, messages):
        normalized, synonyms = self._TABLE.get(messages[-1].content, (messages[-1].content, []))
        return AIMessage(content=json.dumps(
            {"normalized": normalized, "synonyms": synonyms}, ensure_ascii=False))


async def test_query_faq_v2_end_to_end(session_factory, milvus_client):
    client, collection = milvus_client
    base = get_settings()
    if not base.embed_api_key:
        pytest.skip("EMBED_API_KEY 未配置:真链路用例需要 SiliconFlow key")
    # 阈值置 0:真实 rerank 分数分布未校准(占位 0.3 会把低分真命中误闸);embed_dim 用真 1024
    settings = base.model_copy(update={"faq_top_k": 3, "rerank_refusal_threshold": 0.0})
    store = KnowledgeVectorStore(client, collection, dim=settings.embed_dim)
    await store.ensure_collection()

    texts = [build_vector_text("退货政策", "邮费政策", "满99包邮,未满8元。"),
             build_vector_text("商品FAQ", "怎么开发票?", "备注抬头。")]
    vectors = await embed_texts(get_embedder(settings), texts, settings.embed_dim)
    async with session_factory() as s:
        ids = await KnowledgeChunkRepo(s).insert_chunks([
            KnowledgeChunkORM(category="退货政策", questions="邮费政策", answer="满99包邮,未满8元。",
                              content_type="policy", is_key_clause=0),
            KnowledgeChunkORM(category="商品FAQ", questions="怎么开发票?", answer="备注抬头。",
                              content_type="faq", is_key_clause=0),
        ])
    await store.upsert_full(ids, texts, vectors, ["退货政策", "商品FAQ"])

    # embedder/reranker 不注入 → 懒构造真 SiliconFlow 客户端(真 embed + 真 hybrid + 真 rerank)
    tool = make_query_faq(session_factory, settings, store=store, rewriter=FixedRewriter())
    out = json.loads(await tool.ainvoke({"keyword": "邮费多少钱"}))
    items = out["results"]
    assert set(out) == {"results"}                  # 真命中不带 hint
    assert len(items) == 2                          # top_k=3 内两条都回查物化,缺行不打折
    assert set(items[0]) == {"n", "chunk_id", "section_path",
                             "question", "answer", "category", "score"}
    assert items[0]["n"] == 1 and items[0]["chunk_id"] == ids[0]
    assert items[0]["answer"].startswith("满99包邮")
    assert isinstance(items[0]["score"], float) and items[0]["score"] > 0.0

    # category 过滤走真 Milvus expr:只剩发票块(阈值为 0,低分也不会被闸)
    out_faq = json.loads(await tool.ainvoke({"keyword": "发票", "category": "商品FAQ"}))
    assert [i["category"] for i in out_faq["results"]] == ["商品FAQ"]
    assert out_faq["results"][0]["chunk_id"] == ids[1]
