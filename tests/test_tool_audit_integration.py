# tests/test_tool_audit_integration.py
"""ToolAuditRepo 真库通路径:落一行后回查,钉中文 ENUM 不乱码、JSON 参数往返、NULL 语义。

先 docker compose up -d 并灌表(docker exec -i cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service < sql/ch08.sql);MySQL 未起自动 skip。
测试按 tool_call_id='ch08_test' 精准清理自己那条(不 TRUNCATE,不碰其他行)。
"""
import pytest
import sqlalchemy as sa
from sqlalchemy import delete

pytestmark = pytest.mark.integration

from app.db.models import ToolAuditLogORM
from app.tools.audit import ToolAuditRepo

TEST_CALL_ID = "ch08_test"


async def _cleanup(session_factory):
    async with session_factory() as s:
        await s.execute(delete(ToolAuditLogORM).where(ToolAuditLogORM.tool_call_id == TEST_CALL_ID))
        await s.commit()


async def test_log_round_trip_chinese_status_and_json(session_factory):
    await _cleanup(session_factory)
    try:
        await ToolAuditRepo(session_factory).log(
            conversation_id="7", tool_call_id=TEST_CALL_ID, tool_name="query_order",
            tool_source="builtin", mcp_server=None, arguments={"order_id": "1", "detail": "订单"},
            result_summary="x" * 900, status="校验拦下", error_message="参数缺失",
            retry_count=2, duration_ms=31)
        async with session_factory() as s:
            row = (await s.execute(sa.select(ToolAuditLogORM).where(
                ToolAuditLogORM.tool_call_id == TEST_CALL_ID))).scalar_one()
            assert row.status == "校验拦下"                  # 中文 ENUM 往返不乱码
            assert row.tool_source == "builtin"
            assert row.arguments == {"order_id": "1", "detail": "订单"}   # JSON 原样取回
            assert len(row.result_summary) == 500
            assert (row.conversation_id, row.retry_count, row.duration_ms) == (7, 2, 31)
    finally:
        await _cleanup(session_factory)


async def test_log_null_conversation_and_arguments_are_sql_null(session_factory):
    """无会话上下文 + 无参数:conversation_id/arguments 都必须是 SQL NULL(不是 JSON 'null')。"""
    await _cleanup(session_factory)
    try:
        await ToolAuditRepo(session_factory).log(
            conversation_id="not-a-number", tool_call_id=TEST_CALL_ID, tool_name="create_ticket",
            tool_source="mcp", mcp_server="after_sales", arguments=None, result_summary=None,
            status="权限拒绝", error_message=None, retry_count=0, duration_ms=None)
        async with session_factory() as s:
            row = (await s.execute(sa.select(ToolAuditLogORM).where(
                ToolAuditLogORM.tool_call_id == TEST_CALL_ID))).scalar_one()
            assert row.conversation_id is None and row.arguments is None
            is_null = (await s.execute(sa.text(
                "SELECT conversation_id IS NULL, arguments IS NULL FROM tool_audit_logs "
                "WHERE tool_call_id = :cid"), {"cid": TEST_CALL_ID})).one()
            assert tuple(is_null) == (1, 1)                  # 库内真是 NULL,非 JSON 'null'
    finally:
        await _cleanup(session_factory)
