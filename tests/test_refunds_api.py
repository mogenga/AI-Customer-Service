# tests/test_refunds_api.py
"""/api/refunds 测试(ch06):reasons 静态常量零 DB;POST 写 tickets 表不改会话状态。

同 test_tickets_api 惯例:①真库通路径挂 integration(先 docker compose up -d)——经
conversations 表造一通会话拿数字 id,POST 后查 tickets 新行三字段(description 逐字、
ticket_type「售后」)与 conversations.status 仍「进行中」(spec §6.3:退款只开工单,
不置「已转人工」);②入参校验(conversation_id 非数字串 / reason 不在类目)在探库前,
session_factory=None 即可跑;③DB 不可达(bomb 工厂 / None 工厂)→ 503。跑后按具体
ticket_no/会话 id 删除清理恢复现场(先例 test_repositories)。
"""
import uuid

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import delete

from app.api.routes_refunds import REFUND_REASONS, create_refunds_router
from app.db.models import ConversationORM, TicketORM
from app.repositories.conversations import ConversationRepo


def _client(session_factory) -> httpx.AsyncClient:
    """路由级构造(同 test_tickets_api 惯例):直挂 router + ASGITransport 同事件循环。"""
    app = FastAPI()
    app.include_router(create_refunds_router(session_factory))
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://t")


def _boom_factory(*_a, **_k):
    raise RuntimeError("db down")


async def test_reasons_returns_constant_without_db():
    """GET reasons 是纯静态常量:无 DB 可跑;每次回新列表,调用方改动不污柒常量本体。"""
    async with _client(None) as http:
        r = await http.get("/api/refunds/reasons")
    assert r.status_code == 200
    assert r.json() == {"reasons": REFUND_REASONS}
    assert r.json()["reasons"] is not REFUND_REASONS  # 防御性拷贝,不是常量本体
    # 七类目恒定(spec §6.3,前后端同源)
    assert REFUND_REASONS == ["质量问题", "商品破损", "发错货", "少发漏发",
                              "七天无理由", "不想要了", "其他"]


async def test_post_rejects_bad_input_without_db():
    """conversation_id 非数字串 / reason 不在固定类目 → 400;分支在探库前,不依赖真库。"""
    async with _client(None) as http:
        for bad in ("abc", "12.5", "-1", ""):
            r = await http.post("/api/refunds", json={
                "conversation_id": bad, "order_id": "1001", "reason": "质量问题"})
            assert r.status_code == 400, bad
        r = await http.post("/api/refunds", json={
            "conversation_id": "1", "order_id": "1001", "reason": "随便说说"})
        assert r.status_code == 400
        assert "质量问题" in r.json()["detail"]  # detail 回显合法类目,前端对齐下拉


async def test_post_rejects_bad_order_id_without_db():
    """F3:order_id 必须是非空纯数字串(空串/非数字/负数/小数)→ 400,校验在探库前,
    session_factory=None 即可跑——空单号不得落成无法定位订单的退款工单。"""
    async with _client(None) as http:
        for bad in ("", "abc", "10o1", "-1001", "1001.0", " 1001"):
            r = await http.post("/api/refunds", json={
                "conversation_id": "1", "order_id": bad, "reason": "质量问题"})
            assert r.status_code == 400, bad
            assert "order_id" in r.json()["detail"]


async def test_post_without_db_returns_503():
    """session_factory=None(未挂 DB 通道的装配形态)→ 503,前端展示「稍后重试」。"""
    async with _client(None) as http:
        r = await http.post("/api/refunds", json={
            "conversation_id": "1", "order_id": "1001", "reason": "质量问题"})
    assert r.status_code == 503


async def test_post_db_failure_maps_503():
    """库操作抛错 → 503(HTTPException),detail 带「稍后重试」给前端展示。"""
    async with _client(_boom_factory) as http:
        r = await http.post("/api/refunds", json={
            "conversation_id": "1", "order_id": "1001", "reason": "质量问题"})
    assert r.status_code == 503
    assert "稍后重试" in r.json()["detail"]


@pytest.mark.integration
async def test_create_refund_writes_ticket_and_keeps_conversation_status(session_factory):
    """通路径:200 + ticket_no/message;tickets 新行 description 逐字、类型「售后」;
    会话状态不动(spec §6.3:退款申请不置「已转人工」,与 ch05 建工单端点分轨)。"""
    async with session_factory() as s:
        cid = await ConversationRepo(s).get_or_create(None, f"u-refund-{uuid.uuid4().hex[:6]}")
    body = None
    try:
        async with _client(session_factory) as http:
            r = await http.post("/api/refunds", json={
                "conversation_id": str(cid), "order_id": "1001", "reason": "质量问题"})
        assert r.status_code == 200
        body = r.json()
        assert set(body) == {"ticket_no", "message"}
        async with session_factory() as s:
            row = await s.get(TicketORM, body["ticket_no"])       # 按响应工单号回查新行
            assert row is not None
            assert (row.conversation_id, row.description, row.ticket_type) == (
                cid, "退款申请|订单:1001|原因:质量问题", "售后")
            assert row.status == "待处理"
            assert (await s.get(ConversationORM, cid)).status == "进行中"
    finally:
        async with session_factory() as s:                        # 恢复现场:按具体键删
            if body is not None:                                  # 断言先炸时不让清理二次抛错
                await s.execute(delete(TicketORM).where(TicketORM.ticket_no == body["ticket_no"]))
            await s.execute(delete(ConversationORM).where(ConversationORM.id == cid))
            await s.commit()
