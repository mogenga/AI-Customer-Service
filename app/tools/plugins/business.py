# app/tools/plugins/business.py
"""业务查询插件:登记订单/商品两件只读工具。

query_order / query_product 直接 re-export `app.tools.ecommerce` 的模块级 @tool 原件
(无状态,跨轮复用安全),插件只是把它们包成 ToolSpec 登记进目录,不另做适配。
query_logistics 在本插件**故意不登记**:物流查询由 MCP server 接管同名工具,内置同名项
下线,清单里只能剩 MCP 那一份(Task 2 catalog 的「MCP 覆盖内置」是机制兜底,这里从源头
就不生成内置项)。build 纯构造、零外呼、零阻塞,不需要任何会话上下文。
"""
from app.tools.catalog import PluginContext, ToolSpec
from app.tools.ecommerce import query_order, query_product


def build(ctx: PluginContext) -> list[ToolSpec]:
    return [
        ToolSpec.make(query_order, source="builtin"),
        ToolSpec.make(query_product, source="builtin"),
    ]
