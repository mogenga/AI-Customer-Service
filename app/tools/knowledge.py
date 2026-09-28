# app/tools/knowledge.py
"""FAQ 检索工具(ch03 重写):问句向量化 → Milvus Top-K → MySQL 回查拼出参。

契约不变:入参 keyword:str,出参 {"results":[{question,answer,category}]} / 空结果带 hint。
变化:LIKE 查表 → dense 向量语义检索;docstring 放宽为问题原话(spec §9 决策)。
异常不吞:Milvus/embed 失败直接抛,由 ToolRegistry 兜成错误 JSON(spec §8)。
embedder/store 懒构造(首调才建,闭包缓存):装配期(build_tools)不依赖 EMBED_API_KEY/
Milvus 在线——缺 key 的失败发生在调用时,走 ToolRegistry 兜底而非工具装配炸(评审修复)。
"""
import json

from langchain_core.tools import tool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.knowledge.embeddings import embed_query, get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.repositories.knowledge_chunks import KnowledgeChunkRepo

_HINT = "未命中,请按平台一般规则回答并说明仅供参考"


def make_query_faq(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings | None = None,
    *,
    embedder=None,
    store: KnowledgeVectorStore | None = None,
):
    """生产路径 embedder/store 缺省懒构造(首调缓存);测试注入 fake(embedder/store/settings)。"""
    settings = settings or get_settings()
    state: dict = {"embedder": embedder, "store": store}

    def _real_deps():
        if state["embedder"] is None:
            state["embedder"] = get_embedder(settings)
        if state["store"] is None:
            from pymilvus import AsyncMilvusClient
            state["store"] = KnowledgeVectorStore(
                AsyncMilvusClient(settings.milvus_uri), settings.milvus_collection, settings.embed_dim
            )
        return state["embedder"], state["store"]

    @tool
    async def query_faq(keyword: str) -> str:
        """语义检索平台知识库(常见问题、政策、售后规则)。用户问退换货、发货、发票、邮费等政策类问题时必须先调用。
        Args:
          keyword: 用户问题原话或核心语义,不限字数,如「邮费是多少」「退货要满足什么条件」
        """
        if not keyword.strip():   # 空/纯空白词直接未命中,别把空串发给 embed API(对齐 ch02 search_like 空词返 [])
            return json.dumps({"results": [], "hint": _HINT}, ensure_ascii=False)
        embedder_, store_ = _real_deps()
        vector = await embed_query(embedder_, keyword, settings.embed_dim)
        ids = await store_.search_ids(vector, settings.faq_top_k)
        async with session_factory() as session:
            rows = await KnowledgeChunkRepo(session).get_by_ids(ids)   # 按 Milvus 序回查;缺行滤掉
        if not rows:
            return json.dumps({"results": [], "hint": _HINT}, ensure_ascii=False)
        return json.dumps({"results": [
            {"question": r.questions, "answer": r.answer, "category": r.category} for r in rows
        ]}, ensure_ascii=False)

    return query_faq
