# tests/test_tickets_api.py
"""POST /api/tickets 测试(ch05 T10):只有真库通路径挂 integration(先 docker compose up -d)。

端点是前端「建工单」按钮的后端面,内部直调 ch02 make_create_ticket 工具本体,本文件
只钉三件事:①真库通路径(integration 标记)——先经 conversations 表造一通会话拿数字
id,POST 后查 tickets 新行(description/ticket_type/conversation_id 对得上)与
conversations.status ==「已转人工」;②conversation_id 非数字串 → 400(分支在探库前,
session_factory 不被触,不依赖真库);③工具失败 → 503(bomb 工厂开 session 前即炸,
前端展示「建单失败」,不依赖真库)。②③ 无库可跑,留在快测链(-m "not integration");
跑①后按具体 ticket_no/会话 id 删除清理恢复现场(先例 test_repositories)。
"""
import uuid

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import delete

from app.api.routes_tickets import create_tickets_router
from app.db.models import ConversationORM, TicketORM
from app.repositories.conversations import ConversationRepo


def _client(session_factory) -> httpx.AsyncClient:
    """路由级构造(同 test_rag_eval_api 惯例):直挂 router + ASGITransport 同事件循环。"""
    app = FastAPI()
    app.include_router(create_tickets_router(session_factory))
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://t")


def _boom_factory(*_a, **_k):
    raise RuntimeError("db down")


@pytest.mark.integration
async def test_create_ticket_writes_row_and_flips_status(session_factory):
    """通路径:200 + ticket_no/message;tickets 新行三字段对得上;会话置「已转人工」。"""
    async with session_factory() as s:
        cid = await ConversationRepo(s).get_or_create(None, f"u-ticket-{uuid.uuid4().hex[:6]}")
    body = None
    try:
        async with _client(session_factory) as http:
            r = await http.post("/api/tickets", json={
                "conversation_id": str(cid),
                "description": "收到的商品屏幕碎了,要求退换",
                "ticket_type": "售后",
            })
        assert r.status_code == 200
        body = r.json()
        assert set(body) == {"ticket_no", "message"}
        async with session_factory() as s:
            row = await s.get(TicketORM, body["ticket_no"])       # 按响应工单号回查新行
            assert row is not None
            assert (row.conversation_id, row.description, row.ticket_type) == (
                cid, "收到的商品屏幕碎了,要求退换", "售后")
            assert row.status == "待处理"
            assert (await s.get(ConversationORM, cid)).status == "已转人工"
    finally:
        async with session_factory() as s:                        # 恢复现场:按具体键删
            if body is not None:                                  # 断言先炸时不让清理二次抛错
                await s.execute(delete(TicketORM).where(TicketORM.ticket_no == body["ticket_no"]))
            await s.execute(delete(ConversationORM).where(ConversationORM.id == cid))
            await s.commit()


async def test_create_ticket_rejects_non_numeric_conversation_id():
    """conversation_id 非数字串 → 400;分支在探库前,session_factory=None 即可跑。
    ticket_type 出白名单由 pydantic Literal 钉成 422,顺手一钉。"""
    async with _client(None) as http:
        for bad in ("abc", "12.5", "-1", ""):
            r = await http.post("/api/tickets", json={
                "conversation_id": bad, "description": "x", "ticket_type": "咨询"})
            assert r.status_code == 400, bad
        assert (await http.post("/api/tickets", json={
            "conversation_id": "1", "description": "x", "ticket_type": "其他"})).status_code == 422


async def test_create_ticket_tool_failure_maps_503():
    """工具失败 → 503(HTTPException),detail 带「建单失败」给前端展示。"""
    async with _client(_boom_factory) as http:
        r = await http.post("/api/tickets", json={
            "conversation_id": "1", "description": "x", "ticket_type": "投诉"})
    assert r.status_code == 503
    assert "建单失败" in r.json()["detail"]
