# app/api/routes_chat.py
"""POST /api/chat —— SSE 流式对话。

502 机制(spec §4.4):StreamingResponse 返回后状态码不可再改,所以在路由内先
打开上游流并 await 第一个事件;建连/首事件阶段失败 → HTTP 502;流开始后的中途
错误 → error 事件正常收流。cid 由 chat_service.ensure_conversation(存储层)产生;
存储不可用 → 503。

ch02:user_id 入参(缺省 guest);cid 来自 ensure_conversation(DB 数字串 id);
会话存储不可用 → 503;tool 状态帧经通用透传(逐类型不加分支)。

ch06 订单卡片 resume(spec §6.2):`resume` 载荷({"order_id": str} 或 {"cancelled":
true})存在 → 走 chat_service.stream_resume(校验该 thread 有待定中断,无 → 409
「订单选择已失效,请重新提问」,必须在流开始前回传——与 502 同理,StreamingResponse
提交后状态码不可再改,故 409 也在 first-event 阶段抛出);resume 的 message 仅前端
展示,不入图状态;conversation_id 必填,缺失 → 400(没有 thread 就没有挂起轮,
入口即拦,不碰存储层)。

ch07 D12 超长输入:入口第一件事 count_tokens(message) 判超长 → 400
「消息过长(约 N token,上限 M),请拆开说」,先于 ensure_conversation(不碰存储)
与 resume 校验;不截断——层 1 原话一字不压的前提是原话有限度(D12)。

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
from app.core.tokens import count_tokens
from app.services.graph_service import GraphChatService, NoPendingInterruptError


class ChatRequest(BaseModel):
    conversation_id: str | None = Field(default=None, description="缺省则新建会话")
    message: str = Field(min_length=1, description="用户消息,非空")
    # max_length 对齐 conversations.user_id 列宽 String(64):超长在入口 422,
    # 否则会漏到存储层炸成误导性的 503「会话存储不可用」
    user_id: str | None = Field(default=None, max_length=64, description="访客标识,缺省 guest")
    # ch06 订单卡片续跑载荷:{"order_id": str} 或 {"cancelled": true};缺省 = 正常新轮
    resume: dict | None = Field(default=None, description="订单卡片点选/取消的续跑载荷")


def _sse(event: dict[str, Any]) -> bytes:
    # 单行 JSON(换行已被转义),格式化为 `data: {...}\n\n`
    return format_sse_event(data_str=json.dumps(event, ensure_ascii=False))


def create_chat_router(chat_service: GraphChatService, settings: Settings) -> APIRouter:
    router = APIRouter()

    @router.post("/api/chat")
    async def chat(req: ChatRequest) -> EventSourceResponse:
        # ch07 D12:入口第一件事按唯一 token 口径判超长,先于 ensure_conversation
        # (不碰存储),也先于任何图编排。不截断——层 1 原文一字不压的前提是原话
        # 本来就有限度;超长让用户拆开说,而不是我们悄悄吃掉后半句。
        toks = count_tokens(req.message)
        if toks > settings.max_user_input_tokens:
            raise HTTPException(
                status_code=400,
                detail=(f"消息过长(约 {toks} token,上限 {settings.max_user_input_tokens}),请拆开说"),
            )

        if req.resume is not None and not req.conversation_id:
            # resume 必填会话 id(spec §6.2):没有 thread 就没有「待定中断」可言,
            # 入口即拦,不碰存储层
            raise HTTPException(status_code=400, detail="resume 续跑必须携带 conversation_id")

        try:
            # cid 由存储层产生:不存在的 cid 视为新会话,沿用该 id(spec §4.1);user_id 缺省 guest
            cid = await chat_service.ensure_conversation(req.conversation_id, req.user_id or "guest")
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"会话存储不可用:{exc}") from exc

        # resume 载荷原样透传服务层(顺序:400 入口拦 → 503 存储 → 409 无中断 → 502 上游)
        aiter = (chat_service.stream_resume(cid, req.resume) if req.resume is not None
                 else chat_service.stream_reply(cid, req.message)).__aiter__()
        try:
            first = await aiter.__anext__()
        except StopAsyncIteration:
            first = None
        except NoPendingInterruptError:
            # 卡片已失效/全新 thread:409 与 502 同在 first-event 阶段抛出——流一旦开始
            # 状态码不可再改;detail 与服务层话术同源,前端直接展示
            raise HTTPException(status_code=409, detail="订单选择已失效,请重新提问") from None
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
