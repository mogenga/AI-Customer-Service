# mcp_servers/logistics_server.py
"""物流 MCP Server(端口 8765,Streamable HTTP /mcp)。

复用 app.tools.mock_data.random_logistics:与 ch02 内置 query_logistics 同一份固定
mock(1001/1002/1003),轨迹形状和顺序不分叉。启动:`uv run python -m mcp_servers.logistics_server`。
"""
import json

from mcp.server.fastmcp import FastMCP

from app.tools import mock_data

mcp = FastMCP("logistics", port=8765)


@mcp.tool()
async def query_logistics(order_id: str) -> str:
    """查询订单物流进度(承运商、运单号、轨迹事件)。用户询问「到哪了/什么时候到」时调用。
    Args:
      order_id: 订单号,可选 1001 / 1002 / 1003
    """
    return json.dumps(mock_data.random_logistics(order_id), ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
