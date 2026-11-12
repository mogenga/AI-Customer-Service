# app/tools/knowledge.py
"""FAQ 检索工具(ch04 v2):改写 → hybrid 候选 → MySQL 回查 → 重排 → 检索闸 → 引用出参。

检索与重排全走 T6 检索器(retrieve_with_rerank 内部消化候选融合/缺行跳过/降序截断),
工具不自带检索逻辑,只负责:改写词面分工(spec §5:dense 向量用 normalized、BM25 文本
追加同义词)→ hybrid 取候选 id → get_by_ids 回查 MySQL 建 texts_by_id → 调检索器。
候选需先取一次:retrieve_with_rerank 只收 texts_by_id 不回吐候选,id 得自己查;两次
hybrid 调用同参(Strong 一致下同结果),代价是检索翻倍,换检索逻辑单点收口在 T6。

闸(spec §6 检索闸):重排空(候选空)→ 零召回落池;top1 分数 <
rerank_refusal_threshold → 低分落池——两者都返回拒答 hint。Milvus 有候选而 MySQL
回查全缺行是两库漂移(索引故障,不是知识缺口):返回独立 drift hint、ERROR 留痕,
不落池——落池会把它伪装成知识缺口。RerankInvalidError(上游坏
包体)不由工具吞,直接抛给 ToolRegistry 兜底:工具内看到空结果即「真没检到」。
出参按重排分数序 n=1..k,数组按 interleave_first_last 首尾放置(lost-in-the-middle)。

依赖全懒构造(首调才建,闭包缓存):装配期(make_toolkit_builder)不依赖
EMBED_API_KEY/Milvus/LLM 在线——缺 key 的失败发生在调用时,走 ToolRegistry 兜底而非
工具装配炸(ch03 评审修复沿用)。
"""
import json
import logging

from langchain_core.tools import tool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.llm import get_chat_model
from app.knowledge.embeddings import embed_query, get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.query_rewrite import rewrite_query
from app.knowledge.reranker import get_reranker
from app.knowledge.retriever import interleave_first_last, retrieve_with_rerank
from app.knowledge.texts import build_vector_text
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from app.services.evidence_confidence import snapshot_evidence

# 三条 hint 都不得含「一般规则」(ch04 全串禁令,ch03 兜底文案已废)
_HINT_MISS = "未检索到相关知识,请告知用户暂无法回答该问题,不要编造"   # 空 keyword(没得检索)
_HINT_GATE = "检索证据不足,请告知用户暂无法回答"                       # 零召回/低分(检索了但不可答)
_HINT_DRIFT = "知识库索引异常,请告知用户暂时无法回答并建议稍后重试或转人工,不要编造"

logger = logging.getLogger(__name__)


def _gate_reason(ranked: list[tuple[int, float]], threshold: float) -> str | None:
    """检索闸裁决(两工具共用):None = 放行;str = 落池 reason(调用方回 _HINT_GATE)。

    零召回(候选空/重排无匹配)与 top1 低分同闸不同 reason——ch04 §6 语义,
    after_sales_retrieve 逐字复用,落池口径不因工具分叉。
    """
    if not ranked:
        return "检索零召回"
    top1_score = ranked[0][1]
    if top1_score < threshold:   # 检索闸(低分):分数分布 T13/T16 校准
        return f"重排 top1 分数 {top1_score:.3f} 低于阈值 {threshold}"
    return None


def _ranked_items(ranked: list[tuple[int, float]], row_by_id: dict) -> list[dict]:
    """[(chunk_id, score)] 降序 → n 序 items(n=1..k,含 category;出参与落池快照共用)。

    ranked 的 id 必在 row_by_id(检索器已跳过缺行候选);row 字段 missing 会 KeyError,
    这是契约违反而非可容忍输入,宁可炸也不出半条证据。
    """
    return [
        {"n": n, "chunk_id": cid, "section_path": row_by_id[cid].section_path,
         "question": row_by_id[cid].questions, "answer": row_by_id[cid].answer,
         "category": row_by_id[cid].category, "score": round(score, 4)}
        for n, (cid, score) in enumerate(ranked, start=1)
    ]


def _format_results(ranked: list[tuple[int, float]], row_by_id: dict) -> list[dict]:
    """出参:数组按 interleave_first_last 首尾放置(lost-in-the-middle),n 随条目走。"""
    ranked_items = _ranked_items(ranked, row_by_id)
    return [ranked_items[i - 1] for i in interleave_first_last(len(ranked_items))]


def make_query_faq(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings | None = None,
    *,
    embedder=None,
    store: KnowledgeVectorStore | None = None,
    reranker=None,
    rewriter=None,
    low_conf_sink=None,
    conversation_id: str | None = None,
    user_message: str | None = None,
):
    """生产路径依赖懒构造(首调缓存);测试全 fake 注入。

    rewriter:改写 LLM,缺省懒构造 get_chat_model(settings, temperature=0)——
    与 ExtractionService.override_runnable 同款注入面,测试注入 fake(返回固定 JSON 的
    RunnableLambda),否则单测会真外呼改写模型。
    low_conf_sink:make_low_conf_sink 产物,签名 (raw_question, source, reason, conversation_id,
    *, original_question=None, retrieved_chunks=None)——conversation_id 由本工厂闭包绑定
    (make_toolkit_builder 传入);None = 不落池(ch01/单测形态)。
    user_message(ch04 G4):用户原话,落池时经 original_question 传下去——落池行的
    raw_question 是模型蒸馏出的工具 keyword,补知识要看用户原话;None = 不写该栏(旧调用兼容)。
    retrieved_chunks(ch09):闸拦时带按排名 n 升序的 Top5 召回快照(字段见 snapshot_evidence),
    审核页据此区分「知识真缺失」与「有知识没检到」;零召回 → None(落库 NULL,不是空数组)。
    """
    settings = settings or get_settings()
    state: dict = {"embedder": embedder, "store": store,
                   "reranker": reranker, "rewriter": rewriter}

    def _real_deps():
        if state["embedder"] is None:
            state["embedder"] = get_embedder(settings)
        if state["store"] is None:
            from pymilvus import AsyncMilvusClient
            state["store"] = KnowledgeVectorStore(
                AsyncMilvusClient(settings.milvus_uri), settings.milvus_collection, settings.embed_dim
            )
        if state["reranker"] is None:
            state["reranker"] = get_reranker(settings)
        if state["rewriter"] is None:
            state["rewriter"] = get_chat_model(settings, temperature=0)
        return state["embedder"], state["store"], state["reranker"], state["rewriter"]

    async def _pool(raw_question: str, reason: str,
                    ranked: list[tuple[int, float]], row_by_id: dict) -> None:
        if low_conf_sink is not None:   # sink 本体 best-effort 不抛,闸主流程不受旁路写库影响
            # raw_question 是模型 keyword(蒸馏关键词),用户原话另经 original_question 落栏
            await low_conf_sink(raw_question, "retrieval_low_conf", reason, conversation_id,
                                original_question=user_message,
                                retrieved_chunks=snapshot_evidence(
                                    _ranked_items(ranked, row_by_id)))

    @tool
    async def query_faq(keyword: str, category: str = "") -> str:
        """语义检索平台知识库(常见问题、政策、售后规则),返回带 [n] 序号的证据。用户问退换货、发货、发票、邮费等政策类问题时必须先调用。
        Args:
          keyword: 用户问题原话或核心语义,不限字数,如「邮费是多少」「退货要满足什么条件」
          category: 可选的知识分类过滤(如「商品FAQ > 退换货」),不确定留空即可
        """
        if not keyword.strip():   # 空/纯空白词直接未命中:不外呼不落池(ch03 空词守卫沿用)
            return json.dumps({"results": [], "hint": _HINT_MISS}, ensure_ascii=False)
        embedder_, store_, reranker_, rewriter_ = _real_deps()
        # 改写超时/异常降级为原话,检索照常:独立超时远小于整段工具预算,
        # 避免挂住的改写 LLM 吃掉 embed+hybrid+rerank 的时间
        rewrite = await rewrite_query(rewriter_, keyword,
                                      timeout=settings.rewrite_timeout_seconds)
        query_vector = await embed_query(embedder_, rewrite.normalized, settings.embed_dim)
        bm25_text = " ".join([rewrite.normalized, *rewrite.synonyms])   # 词面扩展只进 BM25 路
        cat = category or None          # 空串 → None(store 侧才不拼 expr)
        cand_top_k = max(settings.hybrid_candidates, settings.faq_top_k)

        # hybrid 候选 id(与检索器内部同参,Strong 一致下两次同结果)→ MySQL 回查建 texts_by_id
        cand = await store_.hybrid_search_ids(bm25_text, query_vector, cand_top_k, cat,
                                              settings.hybrid_candidates)
        async with session_factory() as session:
            rows = await KnowledgeChunkRepo(session).get_by_ids(
                [cid for cid, _ in cand])   # 按候选序回查;缺行滤掉
        if cand and not rows:   # Milvus 有候选、MySQL 全缺行 = 两库漂移,不是知识缺口
            logger.error("[query_faq] 索引漂移:Milvus 候选 %d 条,MySQL 回查 0 行;"
                         "请跑 build_knowledge --rebuild", len(cand))
            return json.dumps({"results": [], "hint": _HINT_DRIFT}, ensure_ascii=False)
        texts_by_id = {r.id: build_vector_text(r.category, r.questions, r.answer) for r in rows}

        ranked = await retrieve_with_rerank(
            store=store_, reranker=reranker_, query_text=bm25_text, query_vector=query_vector,
            top_k=settings.faq_top_k, texts_by_id=texts_by_id, category=cat,
            candidates=settings.hybrid_candidates)   # [(chunk_id, 分数)] 已降序
        reason = _gate_reason(ranked, settings.rerank_refusal_threshold)  # 零召回/低分落池
        if reason is not None:
            await _pool(keyword, reason, ranked, {r.id: r for r in rows})
            return json.dumps({"results": [], "hint": _HINT_GATE}, ensure_ascii=False)

        return json.dumps({"results": _format_results(ranked, {r.id: r for r in rows})},
                          ensure_ascii=False)

    return query_faq
