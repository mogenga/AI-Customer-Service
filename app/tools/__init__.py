# app/tools/__init__.py
"""工具集装配:mock 三件套 + DB 两件套(faq/create_ticket 按会话绑定)。"""
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.tools.ecommerce import query_logistics, query_order, query_product
from app.tools.knowledge import make_query_faq
from app.tools.ticketing import make_create_ticket

__all__ = ["build_tools"]


def build_tools(session_factory: async_sessionmaker[AsyncSession], conversation_id: str) -> list:
    # 要求数字串 cid(DB store 产物);InMemory 的 c- 前缀 id 会在此抛 ValueError,T12 接 DB 后才安全
    cid = int(conversation_id)
    return [
        query_order,
        query_product,
        query_logistics,
        make_query_faq(session_factory, get_settings()),
        make_create_ticket(session_factory, cid),
    ]
