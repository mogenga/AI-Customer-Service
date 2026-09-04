# app/services/session_store.py
"""会话存储。本章为内存实现;后续章节换数据库时新增 SessionStore 的其他实现即可,服务层不动。

保证单次调用原子;跨调用的读-改-写序列不保证原子(本章每请求单写者)。内存实现无上限/无淘汰,不可直接上生产。
"""
import threading
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from langchain_core.messages import BaseMessage


@runtime_checkable
class SessionStore(Protocol):
    def get_history(self, conversation_id: str) -> list[BaseMessage]: ...
    def append(self, conversation_id: str, messages: Sequence[BaseMessage]) -> None: ...
    def exists(self, conversation_id: str) -> bool: ...


class InMemorySessionStore:
    def __init__(self) -> None:
        self._data: dict[str, list[BaseMessage]] = {}
        self._lock = threading.Lock()

    def get_history(self, conversation_id: str) -> list[BaseMessage]:
        with self._lock:
            return list(self._data.get(conversation_id, []))

    def append(self, conversation_id: str, messages: Sequence[BaseMessage]) -> None:
        with self._lock:
            self._data.setdefault(conversation_id, []).extend(messages)

    def exists(self, conversation_id: str) -> bool:
        with self._lock:
            return conversation_id in self._data
