# tests/test_mcp_servers.py
"""两个 MCP Server 的工具单测:直接调用工具函数本体断言出参,不起真实进程。

mcp 1.30 的 `@mcp.tool()` 登记后原样返回函数对象(不包 wrapper),故直接 await 调用;
注册元数据(工具名/参数 schema/中文描述/端口/path)另用 `mcp.list_tools()` 与
`mcp.settings` 钉住——描述就是模型经 MCP 看到的说明,不能空。
"""
import json

import pytest

from app.tools import mock_data
from mcp_servers import after_sales_server, logistics_server

# 只给已签收订单真实退货阶段;未签收(运输中/待发货)是「无法发起退货」两种状态
DELIVERED_STAGES = ("待寄回", "已寄回", "质检中", "退款中", "已完成")
UNSIGNED_STAGES = ("待签收", "未发货")
RETURN_STAGES = DELIVERED_STAGES + UNSIGNED_STAGES

WARRANTY_KEYS = {"order_id", "in_warranty", "warranty_until", "warranty_scope", "message"}
RETURN_KEYS = {"order_id", "stage", "updated_at", "next_step", "message"}

# 保修自签收起算(KB 售后手册/退货政策:12 个月自签收日起算):
# 1001 已签收 → 在保至 2027-10-15;1002/1003 未签收 → 保修未起算,无截止日
EXPECTED_AFTER_SALES = {
    "1001": (True, "已完成"),
    "1002": (False, "待签收"),
    "1003": (False, "未发货"),
}


async def test_logistics_tool_matches_builtin_shape():
    data = json.loads(await logistics_server.query_logistics("1001"))
    assert data["carrier"] and data["tracking_no"].startswith("SF")
    assert data["events"][0]["status"] == "已签收"      # 最新在前
    assert data == mock_data.random_logistics("1001")   # 与内置 mock 同源


async def test_logistics_unknown_order_returns_error():
    assert json.loads(await logistics_server.query_logistics("9999")) == {
        "error": "order_not_found", "order_id": "9999"}


@pytest.mark.parametrize("order_id", ["1001", "1002", "1003"])
async def test_warranty_payload_shape_and_fixed_values(order_id):
    data = json.loads(await after_sales_server.query_warranty(order_id))
    assert set(data) == WARRANTY_KEYS
    assert data["order_id"] == order_id
    assert data["in_warranty"] == EXPECTED_AFTER_SALES[order_id][0]
    assert isinstance(data["in_warranty"], bool)
    if order_id == "1001":
        assert data["warranty_until"] == "2027-10-15"
    else:                       # 未签收:保修未起算,无截止日
        assert data["warranty_until"] is None
    assert data["warranty_scope"] and data["message"]


async def test_warranty_is_derived_from_signed_at():
    """生命周期自洽:保修 12 个月自签收日起算;未签收 → 未起算(截止日 None)。"""
    for order_id, order in mock_data.FIXED_ORDERS.items():
        data = json.loads(await after_sales_server.query_warranty(order_id))
        signed_at = order["signed_at"]
        if signed_at is None:
            assert data["in_warranty"] is False
            assert data["warranty_until"] is None
            assert "未" in data["message"] and "签收" in data["message"]
        else:
            signed = signed_at[:10]
            assert data["warranty_until"] == f"{int(signed[:4]) + 1}{signed[4:]}"
            assert data["in_warranty"] is True


async def test_return_stage_respects_delivery_lifecycle():
    """退货只能在签收后发起:未签收订单不得出现质检/寄回/退款等已签收阶段。"""
    for order_id, order in mock_data.FIXED_ORDERS.items():
        data = json.loads(await after_sales_server.query_return_progress(order_id))
        if order["signed_at"] is None:
            assert data["stage"] in UNSIGNED_STAGES
            assert data["stage"] not in DELIVERED_STAGES
        else:
            assert data["stage"] in DELIVERED_STAGES


@pytest.mark.parametrize("order_id", ["1001", "1002", "1003"])
async def test_return_progress_payload_shape_and_fixed_values(order_id):
    data = json.loads(await after_sales_server.query_return_progress(order_id))
    assert set(data) == RETURN_KEYS
    assert data["order_id"] == order_id
    assert data["stage"] == EXPECTED_AFTER_SALES[order_id][1]
    assert data["stage"] in RETURN_STAGES
    assert data["updated_at"] and data["next_step"] and data["message"]


@pytest.mark.parametrize("tool_name", ["query_warranty", "query_return_progress"])
async def test_after_sales_unknown_order_returns_error(tool_name):
    tool = getattr(after_sales_server, tool_name)
    assert json.loads(await tool("9999")) == {"error": "order_not_found", "order_id": "9999"}


async def test_after_sales_mock_is_deterministic_per_order():
    """验收演示可复现:同一 order_id 连调两次,序列化结果逐字一致。"""
    for order_id in EXPECTED_AFTER_SALES:
        for tool in (after_sales_server.query_warranty,
                     after_sales_server.query_return_progress):
            assert await tool(order_id) == await tool(order_id)


async def test_servers_register_tools_with_port_and_http_path():
    assert logistics_server.mcp.name == "logistics"
    assert logistics_server.mcp.settings.port == 8765
    assert logistics_server.mcp.settings.streamable_http_path == "/mcp"
    log_tools = {t.name: t for t in await logistics_server.mcp.list_tools()}
    assert set(log_tools) == {"query_logistics"}
    assert "物流" in log_tools["query_logistics"].description
    assert log_tools["query_logistics"].inputSchema["required"] == ["order_id"]

    assert after_sales_server.mcp.name == "after_sales"
    assert after_sales_server.mcp.settings.port == 8766
    assert after_sales_server.mcp.settings.streamable_http_path == "/mcp"
    sales_tools = {t.name: t for t in await after_sales_server.mcp.list_tools()}
    assert set(sales_tools) == {"query_warranty", "query_return_progress"}
    for name, keyword in (("query_warranty", "保修"), ("query_return_progress", "退货")):
        assert keyword in sales_tools[name].description
        assert sales_tools[name].inputSchema["required"] == ["order_id"]
