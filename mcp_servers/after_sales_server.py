# mcp_servers/after_sales_server.py
"""售后 MCP Server(端口 8766,Streamable HTTP /mcp)。

保修/退货进度 mock 按 order_id 固定成表(无随机、无当前时间),验收演示可逐字复现;
订单键与 app.tools.mock_data.FIXED_ORDERS 对齐(1001/1002/1003),未知单号回
order_not_found。数据遵守订单生命周期与平台政策:保修 12 个月自签收日起算
(KB 售后手册/退货政策),未签收则保修未起算、也不能发起退货。
启动:`uv run python -m mcp_servers.after_sales_server`。
"""
import json

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("after_sales", port=8766)

_SCOPE = "整机一年保修(人为损坏除外)"

# order_id → 两组 mock;关键字段固定,不依赖 random / 当前时间。
# 1001 已签收 2026-10-15 → 保修至 2027-10-15,可走完整退货流程;
# 1002 运输中 / 1003 待发货,均未签收 → 保修未起算、退货尚未可发起。
_AFTER_SALES: dict[str, dict] = {
    "1001": {
        "warranty": {
            "in_warranty": True,
            "warranty_until": "2027-10-15",
            "warranty_scope": _SCOPE,
            "message": "订单 1001 于 2026-10-15 签收,整机保修 12 个月自签收起算,保修至 2027-10-15。",
        },
        "return_progress": {
            "stage": "已完成",
            "updated_at": "2026-10-18 16:20",
            "next_step": "退款已原路退回,无需进一步操作",
            "message": "退货退款已完成,¥599.00 已原路退回。",
        },
    },
    "1002": {
        "warranty": {
            "in_warranty": False,
            "warranty_until": None,
            "warranty_scope": _SCOPE,
            "message": "订单 1002 尚未签收(运输中),保修自签收日起算,暂未起算。",
        },
        "return_progress": {
            "stage": "待签收",
            "updated_at": "2026-10-16 08:45",
            "next_step": "请签收并验收商品;如需退货,可在签收后申请",
            "message": "订单尚未签收,签收后才能发起退货。",
        },
    },
    "1003": {
        "warranty": {
            "in_warranty": False,
            "warranty_until": None,
            "warranty_scope": _SCOPE,
            "message": "订单 1003 尚未发货、未签收,保修自签收日起算,暂未起算。",
        },
        "return_progress": {
            "stage": "未发货",
            "updated_at": "2026-10-16 09:12",
            "next_step": "等待商家发货;发货后可拒收或签收后申请退货",
            "message": "订单尚未发货,暂无法发起退货。",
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
