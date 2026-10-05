# app/tools/__init__.py
"""工具集装配:mock 三件套 + DB 两件套(faq/create_ticket 按会话绑定)。"""
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.tools.ecommerce import query_logistics, query_order, query_product
from app.tools.knowledge import make_query_faq
from app.tools.ticketing import make_create_ticket

__all__ = ["build_tools"]


def build_tools(session_factory: async_sessionmaker[AsyncSession], conversation_id: str,
                user_message: str | None = None, low_conf_sink=None) -> list:
    # user_message 必须稳定在 conversation_id 之后的位置参:main 用
    # partial(build_tools, session_factory, low_conf_sink=...) 装配,ChatService 以
    # (conversation_id, 用户原话) 两个位置参调用,错位会静默丢用户原话(ch04 G4)
    # 要求数字串 cid(DB store 产物);InMemory 的 c- 前缀 id 会在此抛 ValueError,T12 接 DB 后才安全
    cid = int(conversation_id)
    return [
        query_order,
        query_product,
        query_logistics,
        # low_conf_sink:检索闸落池通道(main 装配注入,T10);None = 不落池(单测/ch01 形态)
        # user_message:用户原话,透传检索闸作 original_question(落池补知识用)
        make_query_faq(session_factory, get_settings(),
                       low_conf_sink=low_conf_sink, conversation_id=conversation_id,
                       user_message=user_message),
        make_create_ticket(session_factory, cid),
    ]
