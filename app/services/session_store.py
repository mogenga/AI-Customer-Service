# app/services/session_store.py
"""会话存储。本章为内存实现;后续章节换数据库时新增 SessionStore 的其他实现即可,服务层不动。"""
import threading
from collections.abc import Sequence
from typing import Protocol

from langchain_core.messages import BaseMessage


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
