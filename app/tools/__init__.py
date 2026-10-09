# app/tools/__init__.py
"""工具集装配:make_toolkit_builder——每轮按 (conversation_id, 用户原话) 现做 Toolkit。

ch05 起主力 Agent 的工具面由图状态 Toolkit 承载(business_tools 三件套 + 知识路动态
query_faq + 落池通道),装配收口在这一个工厂:main 装配期调一次拿 builder,
GraphChatService 每轮以 (conversation_id, 用户原话) 两个位置参调用。business_tools
为 app.tools.ecommerce 原件(模块级 @tool 无状态,跨轮复用安全);query_faq 每轮
现做——conversation_id 与 user_message 由本工厂闭包绑定(检索闸落池要用户原话,G4);
low_conf_sink 原样透传(None = 不落池,单测形态)。
create_ticket 不再进 toolkit:建单动作改由 suggest_actions 控制工具上报、路由层接走
(app/tools/ticketing.py 本体保留,已由 /api/tickets 端点直接调用,T10 接线完毕)。
"""
from collections.abc import Callable

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.graph.state import Toolkit
from app.tools.ecommerce import query_logistics, query_order, query_product
from app.tools.knowledge import make_query_faq

__all__ = ["make_toolkit_builder"]


def make_toolkit_builder(session_factory: async_sessionmaker[AsyncSession],
                         settings: Settings, low_conf_sink=None
                         ) -> Callable[[str, str], Toolkit]:
    # user_message 必须稳定在 conversation_id 之后的位置参:GraphChatService 以
    # (conversation_id, 用户原话) 两个位置参调用,错位会静默丢用户原话(ch04 G4)
    def toolkit_builder(conversation_id: str, user_message: str) -> Toolkit:
        return Toolkit(
            business_tools=[query_order, query_product, query_logistics],
            # low_conf_sink:检索闸落池通道(main 装配注入);None = 不落池(单测/ch01 形态)
            # user_message:用户原话,透传检索闸作 original_question(落池补知识用)
            query_faq=make_query_faq(session_factory, settings,
                                     low_conf_sink=low_conf_sink,
                                     conversation_id=conversation_id,
                                     user_message=user_message),
            low_conf_sink=low_conf_sink,
        )

    return toolkit_builder
