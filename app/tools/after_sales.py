# app/tools/after_sales.py
"""售后多查询检索工具(ch06):扩写出的多条查询 → 逐条 embed → 多路 hybrid+rerank →
按 chunk_id 去重合并 → 检索闸 → 与 query_faq 同形引用出参。

与 query_faq 的分工:query_faq 走「改写归一 + 单查询」,本工具走「已扩写的多查询」
(扩写由调用侧 after_sales_retrieve 节点用 expand_query 完成,工具不碰 LLM 改写)。
检索/重排/缺行跳过/降序截断全在 retriever.rerank_candidates(与 query_faq 同一实现),
闸与出参复用 app.tools.knowledge 的 _gate_reason/_format_results 与三条 hint 常量——
两工具的出参形状、落池口径逐字一致,前端 sources 角标与低置信池不需要第二套契约。

候选回查:每个查询的 hybrid 候选各自先取一次(与 rerank_candidates 内部同参,Strong
一致下同结果),全部查询的候选并集按首次出现序一次回查 MySQL 建 texts_by_id——N 条查询
只多一次 DB 往返,不随查询数线性放大。Milvus 有候选而 MySQL 回查全缺行是两库漂移
(索引故障,不是知识缺口):返回独立 drift hint、ERROR 留痕,不落池。

依赖全懒构造(首调才建,闭包缓存),沿用 make_query_faq:装配期不依赖
EMBED_API_KEY/Milvus 在线,缺 key 的失败发生在调用时交给 ToolRegistry 兜底。
"""
import json
import logging

from langchain_core.tools import tool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.knowledge.embeddings import embed_query, get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.reranker import get_reranker
from app.knowledge.retriever import rerank_candidates
from app.knowledge.texts import build_vector_text
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from app.services.evidence_confidence import snapshot_evidence
from app.tools.knowledge import (_HINT_DRIFT, _HINT_GATE, _HINT_MISS, _format_results, _gate_reason,
                                 _ranked_items)

__all__ = ["make_after_sales_retrieve"]

logger = logging.getLogger(__name__)


def make_after_sales_retrieve(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings | None = None,
    *,
    embedder=None,
    store: KnowledgeVectorStore | None = None,
    reranker=None,
    low_conf_sink=None,
    conversation_id: str | None = None,
    user_message: str | None = None,
):
    """生产路径依赖懒构造(首调缓存);测试全 fake 注入。

    low_conf_sink / conversation_id / user_message 语义与 make_query_faq 逐字一致:
    闸拦时 sink 收到 raw_question(本次查询串)、source="retrieval_low_conf"、reason,
    conversation_id 由本工厂闭包绑定,用户原话经 original_question 落栏,
    召回快照经 retrieved_chunks 落栏(零召回 → None);None = 不落池。
    """
    settings = settings or get_settings()
    state: dict = {"embedder": embedder, "store": store, "reranker": reranker}

    def _real_deps():
        if state["embedder"] is None:
            state["embedder"] = get_embedder(settings)
        if state["store"] is None:
            from pymilvus import AsyncMilvusClient
            state["store"] = KnowledgeVectorStore(
                AsyncMilvusClient(settings.milvus_uri), settings.milvus_collection,
                settings.embed_dim)
        if state["reranker"] is None:
            state["reranker"] = get_reranker(settings)
        return state["embedder"], state["store"], state["reranker"]

    async def _pool(raw_question: str, reason: str,
                    ranked: list[tuple[int, float]], row_by_id: dict) -> None:
        if low_conf_sink is not None:   # sink 本体 best-effort 不抛,闸主流程不受旁路写库影响
            await low_conf_sink(raw_question, "retrieval_low_conf", reason, conversation_id,
                                original_question=user_message,
                                retrieved_chunks=snapshot_evidence(
                                    _ranked_items(ranked, row_by_id)))

    @tool
    async def after_sales_retrieve(queries: list[str]) -> str:
        """多查询检索售后政策知识库(退换货条件、时效、运费、例外条款),返回带 [n] 序号的证据。
        Args:
          queries: 2-4 条侧重点不同的检索查询(已扩写),如「七天无理由退货条件」「退货运费谁承担」
        """
        cleaned = [q.strip() for q in queries if isinstance(q, str) and q.strip()]
        if not cleaned:   # 空/纯空白:直接未命中,不外呼不落池(query_faq 空词守卫同款)
            return json.dumps({"results": [], "hint": _HINT_MISS}, ensure_ascii=False)
        embedder_, store_, reranker_ = _real_deps()
        vectors = [await embed_query(embedder_, q, settings.embed_dim) for q in cleaned]

        # 每条查询先取候选(与 rerank_candidates 内部同参)→ 并集按首次出现序一次回查
        cand_top_k = max(settings.hybrid_candidates, settings.faq_top_k)
        candidate_ids: list[int] = []
        seen_ids: set[int] = set()
        for query_text, vector in zip(cleaned, vectors):
            cand = await store_.hybrid_search_ids(query_text, vector, cand_top_k, None,
                                                  settings.hybrid_candidates)
            for cid, _score in cand:
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    candidate_ids.append(cid)
        async with session_factory() as session:
            rows = await KnowledgeChunkRepo(session).get_by_ids(candidate_ids)
        if candidate_ids and not rows:   # Milvus 有候选、MySQL 全缺行 = 两库漂移,不是知识缺口
            logger.error("[after_sales_retrieve] 索引漂移:Milvus 候选 %d 条,MySQL 回查 0 行;"
                         "请跑 build_knowledge --rebuild", len(candidate_ids))
            return json.dumps({"results": [], "hint": _HINT_DRIFT}, ensure_ascii=False)
        texts_by_id = {r.id: build_vector_text(r.category, r.questions, r.answer) for r in rows}

        ranked = await rerank_candidates(
            store=store_, reranker=reranker_, ranked_queries=cleaned, query_vectors=vectors,
            top_k=settings.faq_top_k, texts_by_id=texts_by_id,
            candidates=settings.hybrid_candidates)   # [(chunk_id, 分数)] 已去重降序
        reason = _gate_reason(ranked, settings.rerank_refusal_threshold)  # 零召回/低分落池
        if reason is not None:
            # raw_question 记整轮查询串:补知识时能看到扩写把问题拆成了哪些角度
            await _pool(" / ".join(cleaned), reason, ranked, {r.id: r for r in rows})
            return json.dumps({"results": [], "hint": _HINT_GATE}, ensure_ascii=False)

        return json.dumps({"results": _format_results(ranked, {r.id: r for r in rows})},
                          ensure_ascii=False)

    return after_sales_retrieve
