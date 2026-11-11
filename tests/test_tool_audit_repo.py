# tests/test_tool_audit_repo.py
"""ToolAuditRepo 纯 fake session 单测:字段映射/截断/脏 id 归一/异常外抛,不碰真库。

落库形态由 session_factory 决定(引擎侧每次调用现开 session),故这里只断言
「交给 session.add 的那一行」长什么样,以及 commit 真的被 await 过。
"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.db.models import ToolAuditLogORM
from app.tools.audit import ToolAuditRepo


def _factory() -> tuple[MagicMock, MagicMock]:
    """async_sessionmaker 形状的假工厂:async with factory() as session 拿到假 session。"""
    session = MagicMock()
    session.commit = AsyncMock()
    factory = MagicMock()
    factory.return_value.__aenter__ = AsyncMock(return_value=session)
    factory.return_value.__aexit__ = AsyncMock(return_value=False)
    return factory, session


async def test_log_maps_fields_and_truncates():
    factory, session = _factory()
    repo = ToolAuditRepo(factory)
    await repo.log(conversation_id="7", tool_call_id="c1", tool_name="query_order",
                   tool_source="builtin", mcp_server=None, arguments={"order_id": "1"},
                   result_summary="x" * 900, status="成功", error_message=None,
                   retry_count=2, duration_ms=31)
    row = session.add.call_args.args[0]
    assert isinstance(row, ToolAuditLogORM)
    assert row.conversation_id == 7 and row.retry_count == 2
    assert len(row.result_summary) == 500
    assert row.tool_call_id == "c1" and row.tool_name == "query_order"
    assert row.tool_source == "builtin" and row.mcp_server is None
    assert row.arguments == {"order_id": "1"}
    assert row.status == "成功" and row.duration_ms == 31
    session.commit.assert_awaited_once()


async def test_log_non_numeric_conversation_is_null():
    factory, session = _factory()
    repo = ToolAuditRepo(factory)
    # "²" 过 isdigit 但不过 isdecimal(先例 routes_tickets);None/空串/小数串同样归一为 NULL
    for bad in ("abc", "²", "", "12.5", None):
        session.reset_mock()
        await repo.log(conversation_id=bad, tool_call_id=None, tool_name="query_order",
                       tool_source="builtin", mcp_server=None, arguments=None,
                       result_summary=None, status="失败", error_message="boom",
                       retry_count=0, duration_ms=None)
        row = session.add.call_args.args[0]
        assert row.conversation_id is None, bad


async def test_log_truncates_error_message_and_passes_none_through():
    factory, session = _factory()
    repo = ToolAuditRepo(factory)
    await repo.log(conversation_id=None, tool_call_id=None, tool_name="create_ticket",
                   tool_source="mcp", mcp_server="after_sales", arguments=None,
                   result_summary=None, status="权限拒绝", error_message="e" * 700,
                   retry_count=0, duration_ms=None)
    row = session.add.call_args.args[0]
    assert len(row.error_message) == 512
    assert row.result_summary is None
    # arguments=None 原样交给 ORM(none_as_null=True 负责落 SQL NULL,test_orm_models 钉死)
    assert row.arguments is None
    assert row.mcp_server == "after_sales"


async def test_log_propagates_commit_failure():
    """自身不吞异常:吞在引擎侧,这里必须把写库失败抛给调用方(否则引擎无从记日志)。"""
    factory, session = _factory()
    session.commit = AsyncMock(side_effect=RuntimeError("db down"))
    with pytest.raises(RuntimeError, match="db down"):
        await ToolAuditRepo(factory).log(
            conversation_id="1", tool_call_id=None, tool_name="query_order",
            tool_source="builtin", mcp_server=None, arguments=None, result_summary=None,
            status="成功", error_message=None, retry_count=0, duration_ms=None)
