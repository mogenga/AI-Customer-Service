# app/services/session_store_mysql.py
"""DB 唯一事实源的会话存储:历史读写全走 conversations/messages 表。

cid 语义:get_or_create 返回 conversations.id 的字符串形式;不存在且 hint 非数字
时新建(见 ConversationRepo);append/get_history 的 cid 必须是数字串。
"""
from collections.abc import Sequence

from langchain_core.messages import BaseMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import ConversationORM
from app.repositories.conversations import ConversationRepo
from app.repositories.messages import MessageRepo


class MysqlSessionStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._sf = session_factory

    async def get_or_create(self, cid_hint: str | None, user_id: str) -> str:
        async with self._sf() as session:
            return str(await ConversationRepo(session).get_or_create(cid_hint, user_id))

    async def get_history(self, conversation_id: str) -> list[BaseMessage]:
        async with self._sf() as session:
            return await MessageRepo(session).get_history(int(conversation_id))

    async def append(self, conversation_id: str, messages: Sequence[BaseMessage]) -> None:
        async with self._sf() as session:
            await MessageRepo(session).append(int(conversation_id), messages)

    async def exists(self, conversation_id: str) -> bool:
        # isdecimal 而非 isdigit:上标数字("²")过 isdigit 却过不了 int(),会 500
        if not conversation_id.isdecimal():
            return False
        async with self._sf() as session:
            return await session.get(ConversationORM, int(conversation_id)) is not None
