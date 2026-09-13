# app/services/session_store.py
"""会话存储。ch02 起协议 async 化并新增 get_or_create(cid 产生收敛到存储层);DB 实现在 session_store_mysql.py。

保证单次调用原子;跨调用的读-改-写序列不保证原子(每请求单写者)。内存实现无上限/无淘汰,不可直接上生产。
"""
import threading
import uuid
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from langchain_core.messages import BaseMessage


@runtime_checkable
class SessionStore(Protocol):
    async def get_or_create(self, cid_hint: str | None, user_id: str) -> str: ...
    async def get_history(self, conversation_id: str) -> list[BaseMessage]: ...
    async def append(self, conversation_id: str, messages: Sequence[BaseMessage]) -> None: ...
    async def exists(self, conversation_id: str) -> bool: ...


class InMemorySessionStore:
    """单测用。cid 语义与 ch01 一致:给了 hint 就沿用(哪怕没见过),None/空串才生成新 id。"""

    def __init__(self) -> None:
        self._data: dict[str, list[BaseMessage]] = {}
        self._users: dict[str, str] = {}
        self._lock = threading.Lock()

    async def get_or_create(self, cid_hint: str | None, user_id: str) -> str:
        with self._lock:
            cid = cid_hint if cid_hint else f"c-{uuid.uuid4().hex[:12]}"
            self._data.setdefault(cid, [])
            self._users[cid] = user_id
            return cid

    async def get_history(self, conversation_id: str) -> list[BaseMessage]:
        with self._lock:
            return list(self._data.get(conversation_id, []))

    async def append(self, conversation_id: str, messages: Sequence[BaseMessage]) -> None:
        with self._lock:
            self._data.setdefault(conversation_id, []).extend(messages)

    async def exists(self, conversation_id: str) -> bool:
        with self._lock:
            return conversation_id in self._data
