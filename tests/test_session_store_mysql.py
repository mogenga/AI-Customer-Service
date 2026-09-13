# tests/test_session_store_mysql.py
"""MysqlSessionStore 集成测试:DB 唯一事实源。先 docker compose up -d。"""
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.services.session_store import SessionStore
from app.services.session_store_mysql import MysqlSessionStore

pytestmark = pytest.mark.integration


async def test_implements_protocol(session_factory):
    assert isinstance(MysqlSessionStore(session_factory), SessionStore)


async def test_get_or_create_and_history_round_trip(session_factory):
    store = MysqlSessionStore(session_factory)
    user = f"u-{uuid.uuid4().hex[:6]}"
    cid = await store.get_or_create(None, user)
    assert cid.isdigit()
    assert await store.get_or_create(cid, user) == cid
    msgs = [
        HumanMessage(content="查物流"),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "query_logistics", "args": {"order_id": "1001"}}]),
        ToolMessage(content="{}", tool_call_id="c1"),
        AIMessage(content="顺丰已发货"),
    ]
    await store.append(cid, msgs)
    assert await store.get_history(cid) == msgs
    assert await store.exists(cid) is True


async def test_history_survives_new_engine(session_factory):
    """重启语义:换新 engine(模拟进程重启)后历史仍在——DB 是唯一事实源。"""
    from app.core.config import get_settings
    from app.db.engine import create_db_engine, create_session_factory

    store = MysqlSessionStore(session_factory)
    cid = await store.get_or_create(None, f"u-{uuid.uuid4().hex[:6]}")
    await store.append(cid, [HumanMessage(content="还在吗")])

    engine2 = create_db_engine(get_settings())
    try:
        store2 = MysqlSessionStore(create_session_factory(engine2))
        history = await store2.get_history(cid)
    finally:
        await engine2.dispose()
    assert history == [HumanMessage(content="还在吗")]
