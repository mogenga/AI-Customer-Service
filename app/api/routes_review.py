# app/api/routes_review.py
"""审核后台 API(/api/review,ch09 T8/T12/T13):待审队列列表/详情/通过/驳回 +
评估轮次列表 + 意图成本表。

通过流是飞轮闭环的后半段(spec D15):审核答案 → 写 knowledge_chunks(pending)→ 向量化 →
**两步都成功才置「通过」**。任何一步失败都不能假装通过——没向量化就检索不到,验收 3
(点通过后同问能答对)会落空。向量化失败删掉本次插入的 pending 块再 502,状态保持
「待审」可原样重试;回滚本身失败只记 ERROR 带 chunk id 提示人工清理,对外仍是 502。
重试幂等(I2):插块前按归一化三元组查重,已存在则跳过插入、向量化与置通过照跑——
502 后重试不会落第二份同内容知识块。向量化「未插块」时传空列表,回滚即 no-op。

详情页要能对着召回片段判断,`retrieved_chunks` 从落池快照原样带出(可能为 NULL)。

意图成本(T13)`GET /intent-cost`:Langfuse 未配置 → 503;已配置但查询失败(不可达/
端点 4xx 且无 legacy 可退)→ 503 带可读提示。观测是旁路,这里同样不许把异常抛成 500。
client 经 `intent_cost_client` 注入缝换掉(单测 fake);生产形态缺省取 `get_client()`。

装配:仅生产形态挂载(见 app/main.py);embedder/store 懒构造(首次通过才建,闭包缓存),
工厂本身不碰任何外部服务,测试经 `vectorize` 注入缝替换整段向量化。
"""
import logging
from collections.abc import Awaitable, Callable

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.observability import langfuse_enabled
from app.db.models import KnowledgeChunkORM
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.knowledge.embeddings import get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.texts import normalize_text
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from app.repositories.low_confidence import LowConfidenceRepo
from app.repositories.review_queue import EvalRunRepo, ReviewQueueRepo
from app.services.intent_cost import fetch_intent_cost

logger = logging.getLogger(__name__)

APPROVE_FAILED = "写回知识库失败(检查嵌入上游/Milvus),状态未变可重试"
STATUS_RACED = "状态已被他人变更;知识已写入,请人工核对"


def _iso(dt) -> str | None:
    """DATETIME 秒级精度,isoformat 不带微秒尾巴;None 原样过(同 routes_rag_eval)。"""
    return dt.isoformat(timespec="seconds") if dt is not None else None


def _queue_out(row) -> dict:
    """ReviewQueueORM 行 → 列表/详情共用的队列项形态。"""
    return {
        "id": row.id, "normalized_question": row.normalized_question,
        "ai_suggested_answer": row.ai_suggested_answer,
        "occurrence_count": row.occurrence_count, "review_status": row.review_status,
        "approved_answer": row.approved_answer,
        "created_at": _iso(row.created_at), "updated_at": _iso(row.updated_at),
    }


def _raw_out(row) -> dict:
    """LowConfidenceQuestionORM 行 → 详情页「用户原话」项;快照 JSON 原样透传。"""
    return {
        "id": row.id, "raw_question": row.raw_question,
        "original_question": row.original_question, "source": row.source,
        "reason": row.reason, "retrieved_chunks": row.retrieved_chunks,
        "created_at": _iso(row.created_at),
    }


_METRIC_KEYS = ("recall_at_k", "mrr", "faithfulness")


def _eval_run_items(rows) -> list[dict]:
    """eval_runs 行(新→旧)→ 轮次项:每指标与「更旧一轮」比 delta;最旧一条 delta 为空。

    None(未评上/老行缺键)不参与比较——两侧都有数值才出 delta,避免把「没评上」当 0 读。
    declining = delta 为负的指标名;页面据此标红,顺序随 _METRIC_KEYS。
    """
    items = []
    for i, row in enumerate(rows):
        newer, older = row.metrics or {}, (rows[i + 1].metrics or {}) if i + 1 < len(rows) else {}
        delta = {k: round(newer[k] - older[k], 3) for k in _METRIC_KEYS
                 if isinstance(newer.get(k), (int, float))
                 and isinstance(older.get(k), (int, float))}
        items.append({
            "id": row.id, "triggered_by": row.triggered_by,
            "dataset_size": row.dataset_size, "metrics": row.metrics,
            "created_at": _iso(row.created_at),
            "delta": delta,
            "declining": [k for k in _METRIC_KEYS if delta.get(k, 0) < 0],
        })
    return items


def create_review_router(
    session_factory,
    settings: Settings | None = None,
    *,
    vectorize: Callable[[], Awaitable[int]] | None = None,
    intent_cost_client=None,
) -> APIRouter:
    settings = settings or get_settings()
    state: dict = {"embedder": None, "store": None}

    def _real_deps():
        if state["embedder"] is None:
            state["embedder"] = get_embedder(settings)
        if state["store"] is None:
            from pymilvus import AsyncMilvusClient
            state["store"] = KnowledgeVectorStore(
                AsyncMilvusClient(settings.milvus_uri), settings.milvus_collection, settings.embed_dim
            )
        return state["embedder"], state["store"]

    async def _default_vectorize() -> int:
        """生产形态:复用 ch03 Phase B(懒构造 embedder/store,ensure_collection 后跑)。"""
        embedder_, store_ = _real_deps()
        await store_.ensure_collection()
        return await run_phase_b(VectorizeDeps(
            session_factory=session_factory, store=store_, embedder=embedder_,
            dim=settings.embed_dim, batch_size=settings.embed_batch_size,
        ))

    run_vectorize = vectorize or _default_vectorize
    router = APIRouter(prefix="/api/review")

    @router.get("/queue")
    async def queue(status: str | None = None, page: int = 1, page_size: int = 20) -> dict:
        """待审队列(出现次数降序)+ status 过滤;分页夹紧同 faith-cases(防负 LIMIT 撞 MySQL 1064)。"""
        page, page_size = max(page, 1), max(1, min(page_size, 50))
        async with session_factory() as s:
            rows, total = await ReviewQueueRepo(s).list(status=status, page=page,
                                                        page_size=page_size)
        return {"total": total, "page": page, "page_size": page_size,
                "items": [_queue_out(r) for r in rows]}

    @router.get("/queue/{review_id}")
    async def detail(review_id: int) -> dict:
        """详情:队列项 + 归并进来的用户原话(含落池时的召回快照,可能为 None)。"""
        async with session_factory() as s:
            row = await ReviewQueueRepo(s).get(review_id)
            raws = await LowConfidenceRepo(s).list_by_review(review_id) if row else []
        if row is None:
            raise HTTPException(404, f"未知审核项: {review_id}")
        return {**_queue_out(row), "raws": [_raw_out(r) for r in raws]}

    class ApproveIn(BaseModel):
        approved_answer: str

    @router.post("/queue/{review_id}/approve")
    async def approve(review_id: int, body: ApproveIn) -> dict:
        """通过:写知识块 → 向量化 → 才置「通过」;顺序与失败语义见模块 docstring(D15)。"""
        async with session_factory() as s:
            row = await ReviewQueueRepo(s).get(review_id)
        if row is None:
            raise HTTPException(404, f"未知审核项: {review_id}")
        if row.review_status != "待审":
            raise HTTPException(
                409, f"当前状态「{row.review_status}」不可审核,仅「待审」可通过/驳回")
        answer = body.approved_answer.strip()
        if not answer:
            raise HTTPException(422, "approved_answer 不能为空")

        # I2:重试幂等——502 重试时上次的 pending 块可能仍在(回滚与状态翻转之间崩溃,
        # 或回滚本身失败)。同三元组已存在就不再插第二份;向量化照跑(已 done 是 no-op)。
        triple = (normalize_text("待补知识"), normalize_text(row.normalized_question),
                  normalize_text(answer))
        async with session_factory() as s:
            existing = await KnowledgeChunkRepo(s).load_all_triples()
            if triple in existing:
                logger.info("[review] 审核通过命中既有知识块(重试幂等),跳过插入 review=%s",
                            review_id)
                chunk_ids: list[int] = []
            else:
                chunk_ids = await KnowledgeChunkRepo(s).insert_chunks([
                    KnowledgeChunkORM(
                        category="待补知识", questions=row.normalized_question, answer=answer,
                        section_path="人工审核补充", content_type="faq",
                        is_key_clause=0, vectorize_status="pending",
                    )
                ])
        try:
            await run_vectorize()
        except Exception as exc:
            logger.warning("[review] 审核通过向量化失败 review=%s chunk_ids=%s",
                           review_id, chunk_ids, exc_info=True)
            try:
                async with session_factory() as s:
                    await KnowledgeChunkRepo(s).delete_by_ids(chunk_ids)
            except Exception:
                logger.error("审核通过回滚失败,请人工清理 knowledge_chunks: ids=%s",
                             chunk_ids, exc_info=True)
            raise HTTPException(502, APPROVE_FAILED) from exc

        async with session_factory() as s:
            ok = await ReviewQueueRepo(s).approve(review_id, answer)
        if not ok:
            raise HTTPException(409, STATUS_RACED)
        return {"ok": True, "chunk_ids": chunk_ids}

    @router.post("/queue/{review_id}/reject")
    async def reject(review_id: int) -> dict:
        """驳回:仅「待审」可驳回,不写知识库;驳回即终审(查重候选仍参与比对)。"""
        async with session_factory() as s:
            repo = ReviewQueueRepo(s)
            row = await repo.get(review_id)
            if row is None:
                raise HTTPException(404, f"未知审核项: {review_id}")
            if row.review_status != "待审":
                raise HTTPException(
                    409, f"当前状态「{row.review_status}」不可审核,仅「待审」可通过/驳回")
            ok = await repo.reject(review_id)
        if not ok:                                   # 读到待审与条件回写之间被他人改走
            raise HTTPException(409, "状态已被他人变更,请刷新后重试")
        return {"ok": True}

    @router.get("/eval-runs")
    async def eval_runs(limit: int = 20) -> dict:
        """评估轮次(新→旧,limit 夹紧 1..50):每项带 delta 与 declining,页面画趋势。

        delta 相对「上一轮 OLDER」;最旧一条没有可比的更早轮次,delta 为空对象。
        表空 → {"items": []}(页面容错显示「去跑一次」,不是 404)。
        """
        limit = max(1, min(limit, 50))
        async with session_factory() as s:
            rows = await EvalRunRepo(s).list_recent(limit=limit)
        return {"items": _eval_run_items(rows)}

    @router.get("/langfuse")
    async def langfuse_link() -> dict:
        """Langfuse UI 跳转信息:未配置时 configured=false 且不给 url(前端隐藏入口)。

        只透出 base_url,不带任何密钥——页面拿它拼外链,新窗口打开观测界面。
        """
        configured = langfuse_enabled(settings)
        return {"configured": configured,
                "url": settings.langfuse_base_url if configured else None}

    @router.get("/intent-cost")
    async def intent_cost(days: int = 7) -> dict:
        """按意图的 token 账(近 days 天,夹紧 1..30);机制见 intent_cost 模块 docstring。"""
        days = max(1, min(days, 30))
        if not langfuse_enabled(settings):
            raise HTTPException(503, "Langfuse 未配置(.env 三键),无意图成本可查")
        try:
            # get_client() 也在 try 内:client 构造失败(密钥坏/SDK 不可用)同为观测旁路
            # 故障,应按文档给 503 而不是裸 500
            client = intent_cost_client
            if client is None:
                from langfuse import get_client
                client = get_client()
            items = await fetch_intent_cost(client, days=days)
        except Exception as exc:  # noqa: BLE001 —— 观测是旁路,不能变成 500
            logger.warning("[api:review] 意图成本查询失败", exc_info=True)
            raise HTTPException(503, "Langfuse 意图成本查询失败(检查服务可达与端点版本)") from exc
        return {"days": days, "items": items, "configured": True}

    return router
