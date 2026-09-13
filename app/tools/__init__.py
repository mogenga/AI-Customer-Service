# app/tools/__init__.py
"""工具集装配:mock 三件套 + DB 两件套(faq/create_ticket 按会话绑定)。"""
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.tools.ecommerce import query_logistics, query_order, query_product
from app.tools.knowledge import make_query_faq
from app.tools.ticketing import make_create_ticket

__all__ = ["build_tools"]


def build_tools(session_factory: async_sessionmaker[AsyncSession], conversation_id: str) -> list:
    cid = int(conversation_id)
    return [
        query_order,
        query_product,
        query_logistics,
        make_query_faq(session_factory),
        make_create_ticket(session_factory, cid),
    ]
