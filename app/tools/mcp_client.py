# app/tools/mcp_client.py
"""MCP 清单源:每轮并行拉两个 Server 的工具清单,按 Server 粒度快照回退。

两个 Server 名固定 `logistics` / `after_sales`(Settings 里各有 URL 键),统一
Streamable HTTP 传输;客户端构造一次复用——`get_tools` 每次现连、现列,不跨轮持会话。
整轮刷新由 `asyncio.wait_for(mcp_tool_list_timeout_seconds)` 封顶:超时按刷新失败处理。

失败语义(spec §5.4 / Review Focus 3):任一 Server 抛错或超时,只影响它自己——用该
Server 上次成功快照顶替并 WARN;从未成功过就是空清单。`specs()` 永不抛异常,客服
服务照常起(验收环境需先起 Server)。

D11:客户端以 `handle_tool_errors=False` 构造。adapter 默认 True 会把 MCP `isError`
结果转成正常返回内容喂回模型,那是「MCP 故障伪装成业务空结果」;False 时改为抛
ToolException,故障才会由执行引擎按真故障归类(重试/审计「失败」)。
"""
import asyncio
import logging
from collections.abc import Sequence

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.core.config import Settings
from app.tools.catalog import ToolSpec

logger = logging.getLogger(__name__)

# 固定两台 Server:名字是审计 mcp_server 列与合并覆盖判定的键,不可随 URL 漂移
SERVERS: tuple[str, ...] = ("logistics", "after_sales")


class MCPToolSource:
    """MCP 工具清单源:两 Server 并行取清单,逐 spec 标 mcp_server,故障回退快照。"""

    def __init__(self, settings: Settings, *, client=None) -> None:
        self.settings = settings
        self._client = client or MultiServerMCPClient(
            {
                "logistics": {"transport": "streamable_http",
                              "url": settings.mcp_logistics_url},
                "after_sales": {"transport": "streamable_http",
                                "url": settings.mcp_after_sales_url},
            },
            handle_tool_errors=False,   # D11:isError 必须归真故障,见模块 docstring
        )
        self._snapshots: dict[str, list[ToolSpec]] = {}

    async def specs(self) -> list[ToolSpec]:
        """本轮 MCP 清单(登记序:logistics 在前);任何故障都不抛,只回退快照。"""
        try:
            results = await asyncio.wait_for(
                asyncio.gather(*(self._refresh(server) for server in SERVERS),
                               return_exceptions=True),
                timeout=self.settings.mcp_tool_list_timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.warning("MCP 清单刷新超时(%.1fs),全部沿用上次成功快照",
                           self.settings.mcp_tool_list_timeout_seconds)
            return [spec for server in SERVERS for spec in self._snapshots.get(server, [])]

        specs: list[ToolSpec] = []
        for server, result in zip(SERVERS, results):
            if isinstance(result, BaseException):
                logger.warning("MCP Server %s 清单刷新失败(%s: %s),沿用上次成功快照",
                               server, type(result).__name__, result)
                specs.extend(self._snapshots.get(server, []))
            else:
                specs.extend(result)
        return specs

    async def _refresh(self, server: str) -> list[ToolSpec]:
        """单 Server 取清单并转 spec;成功即替换该 Server 的最近成功快照。"""
        tools = await self._client.get_tools(server_name=server)
        specs = [ToolSpec.make(tool, source="mcp", mcp_server=server) for tool in tools]
        self._snapshots[server] = specs
        return specs
