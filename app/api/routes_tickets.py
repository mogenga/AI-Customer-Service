# app/api/routes_tickets.py
"""工单端点 POST /api/tickets(ch05 T10):前端「建工单」按钮的后端面。

不新写业务逻辑:内部直接调 ch02 的 make_create_ticket 工具本体(写 tickets 表 +
会话置「已转人工」,见 app/tools/ticketing.py),本路由只做参数形态适配——
conversation_id 以字符串进出、isdecimal 校验后转 int(口径同 ConversationRepo:
isdigit 会放过上标数字「²」,int() 再炸);工具出参 JSON 只回 ticket_no/message
给前端,status 等内部字段不透出。工具失败(库不可达/会话不存在等)一律 503,
detail「建单失败」由前端直接展示。装配:仅生产形态(自建引擎)挂载,紧邻 kb
router 条件(见 app/main.py)。
"""
import json
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.tools.ticketing import make_create_ticket


def create_tickets_router(session_factory) -> APIRouter:
    router = APIRouter(prefix="/api/tickets")

    class TicketRequest(BaseModel):
        conversation_id: str
        description: str
        ticket_type: Literal["售后", "投诉", "咨询"]

    @router.post("")
    async def create_ticket(body: TicketRequest) -> dict:
        if not body.conversation_id.isdecimal():
            raise HTTPException(400, "conversation_id 必须是数字串")
        try:
            raw = await make_create_ticket(
                session_factory, int(body.conversation_id)
            ).ainvoke({"description": body.description, "ticket_type": body.ticket_type})
        except Exception as exc:
            raise HTTPException(503, "建单失败,请稍后重试") from exc
        result = json.loads(raw)
        return {"ticket_no": result["ticket_no"], "message": result["message"]}

    return router
