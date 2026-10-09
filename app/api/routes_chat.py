# app/api/routes_chat.py
"""POST /api/chat —— SSE 流式对话。

502 机制(spec §4.4):StreamingResponse 返回后状态码不可再改,所以在路由内先
打开上游流并 await 第一个事件;建连/首事件阶段失败 → HTTP 502;流开始后的中途
错误 → error 事件正常收流。cid 由 chat_service.ensure_conversation(存储层)产生;
存储不可用 → 503。

ch02:user_id 入参(缺省 guest);cid 来自 ensure_conversation(DB 数字串 id);
会话存储不可用 → 503;tool 状态帧经通用透传(逐类型不加分支)。

FastAPI 0.141 实现注记:装饰器上声明 `response_class=EventSourceResponse` 会启用
「生成器端点」SSE 模式——框架要求端点本身是 async 生成器,且响应在生成器首事件
之前就已提交,502 无法回传。故此处不声明 response_class,直接返回 EventSourceResponse
实例(等价普通 StreamingResponse),由 gen 产出 SSE 线路格式字节(复用 fastapi.sse
的 format_sse_event 编码器,中文不转义)。

生成器关闭契约(Task 7 交接):提前放弃服务的异步生成器时(客户端断连/任务取消),
asyncio 的 asyncgen 终结器只在未来某刻运行,须显式 aclose() 才能让服务的 finally
立即把「用户消息 + 部分回复」落历史。502 路径无需再关:异常已穿透服务生成器,
其 finally 已执行、生成器已终结;对已完结生成器 aclose() 是 no-op,gen 的 finally
中统一兜底关闭并以 suppress 防御。
"""
import contextlib
import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.sse import EventSourceResponse, format_sse_event
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.services.graph_service import GraphChatService


class ChatRequest(BaseModel):
    conversation_id: str | None = Field(default=None, description="缺省则新建会话")
    message: str = Field(min_length=1, description="用户消息,非空")
    # max_length 对齐 conversations.user_id 列宽 String(64):超长在入口 422,
    # 否则会漏到存储层炸成误导性的 503「会话存储不可用」
    user_id: str | None = Field(default=None, max_length=64, description="访客标识,缺省 guest")


def _sse(event: dict[str, Any]) -> bytes:
    # 单行 JSON(换行已被转义),格式化为 `data: {...}\n\n`
    return format_sse_event(data_str=json.dumps(event, ensure_ascii=False))


def create_chat_router(chat_service: GraphChatService, settings: Settings) -> APIRouter:
    router = APIRouter()

    @router.post("/api/chat")
    async def chat(req: ChatRequest) -> EventSourceResponse:
        try:
            # cid 由存储层产生:不存在的 cid 视为新会话,沿用该 id(spec §4.1);user_id 缺省 guest
            cid = await chat_service.ensure_conversation(req.conversation_id, req.user_id or "guest")
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"会话存储不可用:{exc}") from exc

        aiter = chat_service.stream_reply(cid, req.message).__aiter__()
        try:
            first = await aiter.__anext__()
        except StopAsyncIteration:
            first = None
        except Exception as exc:
            # 异常已穿透服务生成器:其 finally 已落历史,生成器已终结,无需(也无法)再关
            raise HTTPException(status_code=502, detail=f"上游模型不可用:{exc}") from exc

        async def gen(
            first: dict[str, Any] | None, aiter: AsyncIterator[dict[str, Any]]
        ) -> AsyncIterator[bytes]:
            yield _sse({"type": "meta", "conversation_id": cid, "model": settings.llm_model})
            if first is not None:
                yield _sse(first)
            try:
                async for ev in aiter:
                    yield _sse(ev)
                yield _sse({"type": "done"})
            except Exception as exc:
                yield _sse({"type": "error", "message": f"生成中断:{exc}"})
            finally:
                # 客户端断连(GeneratorExit)/任务取消时确定性关闭上游生成器:
                # 服务的 finally 立即执行而非等 asyncgen 终结器;已完结生成器上为 no-op。
                # 注:send() 在 Starlette 帧内失败时异常不经 gen,关闭退回 asyncgen 终结器(概率极低)
                with contextlib.suppress(Exception):
                    await aclosing(aiter)

        return EventSourceResponse(
            gen(first, aiter),
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
