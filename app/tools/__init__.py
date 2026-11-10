# app/tools/__init__.py
"""工具集装配:make_toolkit_builder——每轮按 (conversation_id, 用户原话) 现做 Toolkit。

ch05 起主力 Agent 的工具面由图状态 Toolkit 承载(business_tools + 知识路动态 query_faq
+ 落池通道),装配收口在这一个工厂:main 装配期调一次拿 builder,GraphChatService 每轮
以 (conversation_id, 用户原话) 两个位置参调用。ch08 起 builder 是**协程**(工具清单含
MCP 每轮现拉),调用点一律 await。query_faq 每轮现做——conversation_id 与 user_message
由本工厂闭包绑定(检索闸落池要用户原话,G4);low_conf_sink 原样透传(None = 不落池,
单测形态)。
create_ticket 不再手写进 toolkit:它由 ticketing 插件在本轮 build 里登记(有 DB 上下文
才出现),这里只吃插件清单。
ch08 工具面两源合并:内置插件(AppPluginRuntime:启动快照 + 每轮覆盖,见
app/tools/runtime.py)在前,MCP 清单源(app/tools/mcp_client.py)在后;重名 MCP 覆盖
内置并 WARN(物流接管的机制保障),合并走 ToolCatalog 同一套登记规则。mcp_source 为
None(单测/无 MCP 形态)→ 只剩内置项。business_tools 与 tool_specs 同源同序:
前者给模型绑定,后者给执行引擎判读写/审计。
ch06 两项沿用:after_sales_retrieve 与 query_faq 同款每轮现做(kwargs 逐字一致);
order_options 为 mock_data.list_orders() 的订单卡片候选(固定 3 张、纯内存零外呼)。
"""
from collections.abc import Awaitable, Callable

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.graph.state import Toolkit
from app.tools import mock_data
from app.tools.after_sales import make_after_sales_retrieve
from app.tools.catalog import ToolCatalog
from app.tools.knowledge import make_query_faq
from app.tools.runtime import AppPluginRuntime

__all__ = ["make_toolkit_builder"]


def make_toolkit_builder(session_factory: async_sessionmaker[AsyncSession],
                         settings: Settings, low_conf_sink=None, *,
                         mcp_source=None, plugin_runtime: AppPluginRuntime | None = None,
                         ) -> Callable[[str, str], Awaitable[Toolkit]]:
    # plugin_runtime 可注入:main 装配建一份实例(挂 app.state 诊断)并传进来,避免这里
    # 再建第二份启动快照;缺省自建,既有调用方/单测行为不变
    runtime = (plugin_runtime if plugin_runtime is not None
               else AppPluginRuntime(settings, session_factory))

    # user_message 必须稳定在 conversation_id 之后的位置参:GraphChatService 以
    # (conversation_id, 用户原话) 两个位置参调用,错位会静默丢用户原话(ch04 G4)
    async def toolkit_builder(conversation_id: str, user_message: str) -> Toolkit:
        # 两源合并:内置插件每轮覆盖在前,MCP 清单在后;ToolCatalog 规则 = 重名 MCP 覆盖内置
        catalog = runtime.round_catalog(conversation_id)   # 每轮新目录,就地登记不污染快照
        if mcp_source is not None:
            for spec in await mcp_source.specs():
                catalog.register(spec)
        merged = catalog.list()
        return Toolkit(
            business_tools=[spec.tool for spec in merged],
            # low_conf_sink:检索闸落池通道(main 装配注入);None = 不落池(单测/ch01 形态)
            # user_message:用户原话,透传检索闸作 original_question(落池补知识用)
            query_faq=make_query_faq(session_factory, settings,
                                     low_conf_sink=low_conf_sink,
                                     conversation_id=conversation_id,
                                     user_message=user_message),
            low_conf_sink=low_conf_sink,
            # 售后多查询检索工具:与 query_faq 同款绑定(同 sink/cid/原话,落池口径逐字一致)
            after_sales_retrieve=make_after_sales_retrieve(
                session_factory, settings,
                low_conf_sink=low_conf_sink,
                conversation_id=conversation_id,
                user_message=user_message),
            # 订单卡片候选(售后槽位选择用):固定 mock 源,纯内存,每轮现取顺序稳定
            order_options=mock_data.list_orders(),
            # 执行引擎的元数据面:name → spec(读写判定/审计来源/参数校验同源)
            tool_specs={spec.name: spec for spec in merged},
        )

    return toolkit_builder
