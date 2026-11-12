# app/api/routes_feedback.py
"""👎 反馈接口 POST /api/feedback(ch09 T9,spec D11):聊天页点踩 → 落池 + checkpoint 回捞。

- 回捞是**尽力**旁路:用 `graph.aget_state({"configurable": {"thread_id": cid}})` 取该会话
  最新一轮;`user_message` 与请求 `question` 去空白后不相等(已换轮/进程重启)→ 无快照;
  相等则 `snapshot_evidence(evidence)`,闲聊/投诉轮 evidence 本就是 None,调用点必须
  `or []` 兜住(纯函数吃 None 会 TypeError)。aget_state 任何异常只 WARN,照常落池。
- 落池直调 `LowConfidenceRepo.insert` 而**不走 sink**:本路由需要行主键(验收 4 要知道
  是否真入池),且 DB 失败必须映射 503——sink 是 best-effort 契约会吞错,用途不同。
  插入成功后调注入的 `on_new(row_id)`(飞轮触发,契约同 make_low_conf_sink:回调失败
  只 WARN,不影响响应)。
- 行字段:source=user_feedback、raw_question=original_question=question、
  conversation_id 数字串才转 int(其余 NULL,口径同 sink/ConversationRepo)。
- question 空串/纯空白 → 422(I3):空问题落库是毒行(飞轮永远「原话为空」跳过),
  pydantic min_length=1 拦空串、submit 里 strip 后再拦纯空白;conversation_id 空串
  照旧落 NULL(不崩)。
- 响应 `{"ok": True, "pooled": True}`;DB 不可用 → 503 统一中文文案(FastAPI 的
  JSONResponse 默认 ensure_ascii=False,中文原样)。
"""
import logging
from collections.abc import Callable

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.repositories.low_confidence import LowConfidenceRepo
from app.services.evidence_confidence import snapshot_evidence

logger = logging.getLogger(__name__)

POOL_FAILED = "反馈提交失败,请稍后重试"
REASON = "用户反馈未解决"


def _normalized(text) -> str:
    """去空白比较(spec D11):空格/换行差异不算「换了轮」;None 按空串(无 checkpoint)。"""
    return "".join(str(text).split()) if text is not None else ""


def create_feedback_router(session_factory, graph, *,
                           on_new: Callable[[int], None] | None = None) -> APIRouter:
    router = APIRouter(prefix="/api/feedback")

    class FeedbackIn(BaseModel):
        conversation_id: str
        # I3:空串/纯空白是毒行——落库后 _process_one_locked 永远「原话为空」跳过,
        # 飞轮无从处理。min_length 拦空串,strip 后再拦纯空白(见 submit)。
        question: str = Field(min_length=1)

    async def _recover_snapshot(conversation_id: str, question: str) -> list[dict] | None:
        """尽力回捞当轮召回快照;取不到(无 checkpoint/已换轮/异常)一律 None 照常落池。"""
        try:
            snapshot = await graph.aget_state(
                {"configurable": {"thread_id": conversation_id}})
            values = snapshot.values
            if _normalized(values.get("user_message")) != _normalized(question):
                return None
            # 闲聊/投诉轮 graph_service 每轮种 "evidence": None → 必须 or [] 防 TypeError
            return snapshot_evidence(values.get("evidence") or [])
        except Exception as exc:      # noqa: BLE001 — 回捞是旁路,不能拦住落池
            logger.warning("[feedback] 快照回捞失败(照常落池) conv=%s: %s",
                           conversation_id, exc, exc_info=True)
            return None

    @router.post("")
    async def submit(body: FeedbackIn) -> dict:
        """点踩:回捞快照 → 落池 → 触发飞轮;DB 不可用 503。空/纯空白问题 422。"""
        if not body.question.strip():
            raise HTTPException(422, "question 不能为空")
        retrieved_chunks = await _recover_snapshot(body.conversation_id, body.question)
        # isdecimal 而非 isdigit:上标数字("²")过 isdigit 却过不了 int()(同 sink 口径);
        # 长度上限同列宽 BIGINT unsigned(20 位):更长的纯数字串会撞 CPython 3.11+ int()
        # 4300 位限制炸成 500,且此端点不鉴权(同 routes_conversations 评审结论)→ 落 NULL
        cid_hint = body.conversation_id
        cid = int(cid_hint) if cid_hint.isdecimal() and len(cid_hint) <= 20 else None
        try:
            async with session_factory() as s:
                row_id = await LowConfidenceRepo(s).insert(
                    conversation_id=cid, raw_question=body.question,
                    source="user_feedback", reason=REASON,
                    original_question=body.question, retrieved_chunks=retrieved_chunks,
                )
        except Exception as exc:      # noqa: BLE001 — 库不可用是唯一要告诉前端的失败
            raise HTTPException(503, POOL_FAILED) from exc
        logger.info("[feedback] 已落池 row_id=%s conv=%s 快照=%s", row_id,
                    body.conversation_id, "有" if retrieved_chunks else "无")
        if on_new is not None:        # 行已入库;回调是旁路,失败只 WARN(同 sink 契约)
            try:
                on_new(row_id)
            except Exception as exc:      # noqa: BLE001
                logger.warning("[feedback] 落池回调失败(不影响响应) row_id=%s: %s",
                               row_id, exc, exc_info=True)
        return {"ok": True, "pooled": True}

    return router
