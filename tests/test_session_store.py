# tests/test_session_store.py
from langchain_core.messages import AIMessage, HumanMessage

from app.services.session_store import InMemorySessionStore, SessionStore


def test_in_memory_store_satisfies_protocol():
    assert isinstance(InMemorySessionStore(), SessionStore)


def test_append_then_get_roundtrip():
    store = InMemorySessionStore()
    store.append("c1", [HumanMessage(content="你好")])
    store.append("c1", [AIMessage(content="您好")])
    history = store.get_history("c1")
    assert [type(m) for m in history] == [HumanMessage, AIMessage]
    assert history[0].content == "你好"


def test_unknown_conversation_returns_empty():
    store = InMemorySessionStore()
    assert store.get_history("nope") == []
    assert store.exists("nope") is False


def test_conversations_isolated():
    store = InMemorySessionStore()
    store.append("c1", [HumanMessage(content="a")])
    store.append("c2", [HumanMessage(content="b")])
    assert store.get_history("c1")[0].content == "a"
    assert store.get_history("c2")[0].content == "b"


def test_get_history_returns_new_list():
    store = InMemorySessionStore()
    store.append("c1", [HumanMessage(content="a")])
    history = store.get_history("c1")
    history.append(AIMessage(content="篡改"))
    assert len(store.get_history("c1")) == 1


def test_empty_append_creates_conversation():
    store = InMemorySessionStore()
    store.append("c1", [])
    assert store.exists("c1") is True
