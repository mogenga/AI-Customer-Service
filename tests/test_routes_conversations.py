# tests/test_routes_conversations.py
"""D16 只读接口:会话列表(首问预览前 50 字/摘要标记/updated_at 倒序)与历史回载
(只留 user 与正文非空 assistant——老数据 tool 行与空正文行天然排除)。

真库集成(先 docker compose up -d):每例自播自清,try/finally 里先删消息再删会话
(FK RESTRICT);user_id 带 uuid 尾巴,避免与演示库既有会话串味、也不跨用例互相污染。
路由级构造同 test_tickets_api 惯例(直挂 router + ASGITransport 同事件循环)。
"""
import uuid
from datetime import datetime

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import delete

from app.api.routes_conversations import create_conversations_router
from app.core.config import Settings
from app.db.models import ConversationORM, MessageORM
from app.main import create_app
from app.repositories.messages import MessageRepo
from app.services.session_store import InMemorySessionStore
from tests.fakes import ScriptedChatModel

_MISSING = 999_999_999  # 不存在的会话 id(演示库到不了这个量级)


def _stub_settings() -> Settings:
    """封闭化 Settings(防真实 .env 串味);路由工厂的 settings 参数与
    create_kb_router/create_rag_eval_router 同形(装配对称),本路由不取用。"""
    return Settings(_env_file=None, llm_base_url="https://x", llm_api_key="k", llm_model="m")


def test_routes_mounted_only_in_production_assembly():
    """装配条件同 tickets/refunds:生产形态(自建引擎)挂两接口;InMemory 单测形态不挂
    (无 DB 通道)。不触 DB:只建 app 检查路由表。"""
    settings = _stub_settings()
    prod_paths = set(create_app(settings).openapi()["paths"])
    assert {"/api/conversations", "/api/conversations/{cid}/messages"} <= prod_paths

    inmem = create_app(
        settings,
        chat_model=ScriptedChatModel(scripted=[AIMessage(content="x")]),
        store=InMemorySessionStore(),
    )
    inmem_paths = set(inmem.openapi()["paths"])
    assert {"/api/conversations", "/api/conversations/{cid}/messages"}.isdisjoint(inmem_paths)
    assert "/api/chat" in inmem_paths   # 聊天主路径仍在(只少只读接口)


def _client(session_factory) -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(create_conversations_router(session_factory, _stub_settings()))
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://t")


async def _seed(session_factory, user_id: str, entries=(), *, summary=None,
                updated_at: datetime | None = None) -> int:
    """建一通会话 + 按序落消息(entries 为 (role, content) 元组),返回会话 id。"""
    async with session_factory() as s:
        extra = {"updated_at": updated_at} if updated_at is not None else {}
        conv = ConversationORM(user_id=user_id, summary=summary, **extra)
        s.add(conv)
        await s.flush()
        s.add_all([
            MessageORM(conversation_id=conv.id, role=role, content=content)
            for role, content in entries
        ])
        await s.commit()
        return conv.id


async def _cleanup(session_factory, cids: list[int]) -> None:
    """删播种行(先子后父,FK 是 RESTRICT);cid 按成功播种的会话收集。"""
    if not cids:
        return
    async with session_factory() as s:
        await s.execute(delete(MessageORM).where(MessageORM.conversation_id.in_(cids)))
        await s.execute(delete(ConversationORM).where(ConversationORM.id.in_(cids)))
        await s.commit()


@pytest.mark.integration
async def test_list_conversations_ordered_and_filtered(session_factory):
    """只回该 user 的会话、updated_at 倒序;preview=最早一条 user 消息;summarized=summary 非空。"""
    u1, u2 = f"u1-{uuid.uuid4().hex[:8]}", f"u2-{uuid.uuid4().hex[:8]}"
    cids: list[int] = []
    try:
        # 旧会话 summary 显式空串:summarized 须为 False(裁定是 IS NOT NULL AND <> '',
        # 只写 IS NOT NULL 会把空投影也亮成「已摘要」)
        old = await _seed(session_factory, u1, [("user", "旧会话第一个问题")],
                          summary="", updated_at=datetime(2026, 1, 1, 9, 0, 0))
        cids.append(old)
        new = await _seed(session_factory, u1, [("user", "新会话第一个问题")],
                          summary="用户问过物流", updated_at=datetime(2026, 1, 2, 9, 0, 0))
        cids.append(new)
        other = await _seed(session_factory, u2, [("user", "别人的会话")],
                            updated_at=datetime(2026, 1, 3, 9, 0, 0))
        cids.append(other)

        async with _client(session_factory) as http:
            r = await http.get("/api/conversations", params={"user_id": u1})
        assert r.status_code == 200
        items = r.json()["items"]
        assert [it["id"] for it in items] == [new, old]          # updated_at 倒序,且不含 u2
        assert [it["preview"] for it in items] == ["新会话第一个问题", "旧会话第一个问题"]
        assert [it["summarized"] for it in items] == [True, False]
        for it in items:
            assert set(it) == {"id", "preview", "summarized", "created_at", "updated_at"}
            # 两个时间列都是 ISO 串,可解析
            assert datetime.fromisoformat(it["created_at"]) and datetime.fromisoformat(it["updated_at"])
        assert datetime.fromisoformat(items[0]["updated_at"]) > datetime.fromisoformat(items[1]["updated_at"])

        async with _client(session_factory) as http:
            default_items = (await http.get("/api/conversations")).json()["items"]
        assert {new, old, other}.isdisjoint({it["id"] for it in default_items})  # 缺省 guest,不串用户
    finally:
        await _cleanup(session_factory, cids)


@pytest.mark.integration
async def test_list_reflects_activity_order_after_append(session_factory):
    """I2 回归(终审):侧栏排序必须反映「最近有没有说话」。往更老的会话追加一条消息后,
    它排到该用户列表首位——修复前 append 从不碰 conversations.updated_at,列表实际是
    创建序(新会话永远压着刚聊过的老会话)。"""
    user = f"u-order-{uuid.uuid4().hex[:8]}"
    cids: list[int] = []
    try:
        old = await _seed(session_factory, user, [("user", "老会话第一个问题")],
                          updated_at=datetime(2026, 1, 1, 9, 0, 0))
        cids.append(old)
        new = await _seed(session_factory, user, [("user", "新会话第一个问题")],
                          updated_at=datetime(2026, 1, 2, 9, 0, 0))
        cids.append(new)

        async with _client(session_factory) as http:
            before = (await http.get("/api/conversations", params={"user_id": user})).json()["items"]
        assert [it["id"] for it in before] == [new, old]        # 初始:创建序

        async with session_factory() as s:
            await MessageRepo(s).append(old, [HumanMessage(content="老会话刚追问了一句")])

        async with _client(session_factory) as http:
            after = (await http.get("/api/conversations", params={"user_id": user})).json()["items"]
        assert [it["id"] for it in after] == [old, new]         # 追加后:老会话浮到首位
        assert after[0]["preview"] == "老会话第一个问题"          # 预览仍取最早一条 user 消息
    finally:
        await _cleanup(session_factory, cids)


@pytest.mark.integration
async def test_list_preview_truncates_to_50(session_factory):
    """首问超过 50 字 → preview 恰好 50 字且是原话前缀(不加省略号)。"""
    user = f"u-long-{uuid.uuid4().hex[:8]}"
    long_q = "退" * 30 + "货" * 30                       # 60 字
    cids: list[int] = []
    try:
        cid = await _seed(session_factory, user,
                          [("user", long_q), ("user", "后续追问")])
        cids.append(cid)
        async with _client(session_factory) as http:
            items = (await http.get("/api/conversations", params={"user_id": user})).json()["items"]
        assert len(items) == 1
        assert len(items[0]["preview"]) == 50
        assert items[0]["preview"] == long_q[:50]        # 取最早一条,不是「后续追问」
        assert "…" not in items[0]["preview"] and "..." not in items[0]["preview"]
    finally:
        await _cleanup(session_factory, cids)


@pytest.mark.integration
async def test_messages_filters_legacy_rows(session_factory):
    """老数据 tool 行与 content=NULL 的 assistant 行被滤掉;其余按 id 升序。"""
    user = f"u-msg-{uuid.uuid4().hex[:8]}"
    cids: list[int] = []
    try:
        cid = await _seed(session_factory, user, [
            ("user", "订单 1001 什么时候发货"),
            ("tool", "工具结果:已发货"),
            ("assistant", None),
            ("assistant", "您的订单 1001 已由顺丰发出"),
        ])
        cids.append(cid)
        async with _client(session_factory) as http:
            r = await http.get(f"/api/conversations/{cid}/messages")
        assert r.status_code == 200
        items = r.json()["items"]
        assert [it["role"] for it in items] == ["user", "assistant"]
        assert [it["content"] for it in items] == ["订单 1001 什么时候发货", "您的订单 1001 已由顺丰发出"]
        for it in items:
            assert set(it) == {"role", "content", "created_at"}
            assert datetime.fromisoformat(it["created_at"])
    finally:
        await _cleanup(session_factory, cids)


@pytest.mark.integration
async def test_messages_404_unknown_conversation(session_factory):
    """会话不存在 → 404;cid 非十进制数字串同样 404(不是 422/500);4301+ 位纯数字串
    (CPython 3.11+ int() 的 4300 位上限)也必须 404,不能炸成 500——公网无鉴权 GET。"""
    async with _client(session_factory) as http:
        missing = await http.get(f"/api/conversations/{_MISSING}/messages")
        non_numeric = await http.get("/api/conversations/abc/messages")
        overflow = await http.get("/api/conversations/" + "9" * 5000 + "/messages")
    assert missing.status_code == 404
    assert non_numeric.status_code == 404
    assert overflow.status_code == 404
    # 超长数字串与非数字串同一条「查无此会话」文案(超长 cid 不回显)
    assert overflow.json()["detail"] == non_numeric.json()["detail"]


@pytest.mark.integration
async def test_messages_empty_conversation_returns_empty_items(session_factory):
    """会话存在但一条消息都没有 → 200 + 空 items(不是 404)。"""
    user = f"u-empty-{uuid.uuid4().hex[:8]}"
    cids: list[int] = []
    try:
        cid = await _seed(session_factory, user)
        cids.append(cid)
        async with _client(session_factory) as http:
            r = await http.get(f"/api/conversations/{cid}/messages")
        assert r.status_code == 200
        assert r.json() == {"items": []}
    finally:
        await _cleanup(session_factory, cids)
