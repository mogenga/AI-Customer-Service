# mcp_servers/after_sales_server.py
"""售后 MCP Server(端口 8766,Streamable HTTP /mcp)。

保修/退货进度 mock 按 order_id 固定成表(无随机、无当前时间),验收演示可逐字复现;
订单键与 app.tools.mock_data.FIXED_ORDERS 对齐(1001/1002/1003),未知单号回
order_not_found。启动:`uv run python -m mcp_servers.after_sales_server`。
"""
import json

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("after_sales", port=8766)

_SCOPE = "整机一年保修(人为损坏除外)"

# order_id → 两组 mock;关键字段固定,不依赖 random / 当前时间
_AFTER_SALES: dict[str, dict] = {
    "1001": {   # 已签收(2026-10-15),在保;退货已完成
        "warranty": {
            "in_warranty": True,
            "warranty_until": "2027-10-15",
            "warranty_scope": _SCOPE,
            "message": "订单 1001 于 2026-10-15 签收,整机保修仍在有效期内,保修至 2027-10-15。",
        },
        "return_progress": {
            "stage": "已完成",
            "updated_at": "2026-10-18 16:20",
            "next_step": "退款已原路退回,无需进一步操作",
            "message": "退货退款已完成,¥599.00 已原路退回。",
        },
    },
    "1002": {   # 运输中未签收,在保;退货包裹质检中
        "warranty": {
            "in_warranty": True,
            "warranty_until": "2027-10-14",
            "warranty_scope": _SCOPE,
            "message": "订单 1002 尚未签收,商品自下单之日起享受一年保修,保修至 2027-10-14。",
        },
        "return_progress": {
            "stage": "质检中",
            "updated_at": "2026-10-17 10:05",
            "next_step": "质检通过后进入退款,预计 1-2 个工作日",
            "message": "退货包裹已到达质检中心,正在质检。",
        },
    },
    "1003": {   # 待发货,已过保;退货申请待寄回
        "warranty": {
            "in_warranty": False,
            "warranty_until": "2025-10-16",
            "warranty_scope": _SCOPE,
            "message": "订单 1003 对应商品已超出保修期(保修至 2025-10-16),维修需自费。",
        },
        "return_progress": {
            "stage": "待寄回",
            "updated_at": "2026-10-16 09:30",
            "next_step": "请在 7 天内将商品寄回,并填写退货物流单号",
            "message": "退货申请已受理,等待寄回商品。",
        },
    },
}


def _not_found(order_id: str) -> str:
    return json.dumps({"error": "order_not_found", "order_id": order_id}, ensure_ascii=False)


@mcp.tool()
async def query_warranty(order_id: str) -> str:
    """查询订单商品的保修状态(是否在保、保修截止日期、保修范围)。用户询问「还在保修期吗/能不能保修」时调用。
    Args:
      order_id: 订单号,可选 1001 / 1002 / 1003
    """
    data = _AFTER_SALES.get(order_id)
    if data is None:
        return _not_found(order_id)
    return json.dumps({"order_id": order_id, **data["warranty"]}, ensure_ascii=False)


@mcp.tool()
async def query_return_progress(order_id: str) -> str:
    """查询退货退款进度(当前阶段、更新时间、下一步操作)。用户询问「退货到哪一步了/什么时候退款」时调用。
    Args:
      order_id: 订单号,可选 1001 / 1002 / 1003
    """
    data = _AFTER_SALES.get(order_id)
    if data is None:
        return _not_found(order_id)
    return json.dumps({"order_id": order_id, **data["return_progress"]}, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
