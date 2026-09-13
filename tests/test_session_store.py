# tests/test_session_store.py
from langchain_core.messages import AIMessage, HumanMessage

from app.services.session_store import InMemorySessionStore, SessionStore


def test_in_memory_store_satisfies_protocol():
    assert isinstance(InMemorySessionStore(), SessionStore)


async def test_append_then_get_roundtrip():
    store = InMemorySessionStore()
    await store.append("c1", [HumanMessage(content="你好")])
    await store.append("c1", [AIMessage(content="您好")])
    history = await store.get_history("c1")
    assert [type(m) for m in history] == [HumanMessage, AIMessage]
    assert history[0].content == "你好"


async def test_unknown_conversation_returns_empty():
    store = InMemorySessionStore()
    assert await store.get_history("nope") == []
    assert await store.exists("nope") is False


async def test_conversations_isolated():
    store = InMemorySessionStore()
    await store.append("c1", [HumanMessage(content="a")])
    await store.append("c2", [HumanMessage(content="b")])
    assert (await store.get_history("c1"))[0].content == "a"
    assert (await store.get_history("c2"))[0].content == "b"


async def test_get_history_returns_new_list():
    store = InMemorySessionStore()
    await store.append("c1", [HumanMessage(content="a")])
    history = await store.get_history("c1")
    history.append(AIMessage(content="篡改"))
    assert len(await store.get_history("c1")) == 1


async def test_empty_append_creates_conversation():
    store = InMemorySessionStore()
    await store.append("c1", [])
    assert await store.exists("c1") is True


async def test_get_or_create_none_generates_c_prefixed_id():
    store = InMemorySessionStore()
    cid = await store.get_or_create(None, "u1")
    assert cid.startswith("c-")
    assert len(cid) == len("c-") + 12


async def test_get_or_create_hint_is_reused_even_if_unknown():
    store = InMemorySessionStore()
    assert await store.get_or_create("c-abc", "u1") == "c-abc"
    # 同一 hint 再取仍原样返回(不生成新 id)
    assert await store.get_or_create("c-abc", "u1") == "c-abc"


async def test_get_or_create_repeated_cid_reuses_id_across_users():
    # 同 cid 不同 user_id:user 记录被覆盖更新;对外可见行为是 cid 仍原样返回
    store = InMemorySessionStore()
    first = await store.get_or_create("c-abc", "u1")
    second = await store.get_or_create("c-abc", "u2")
    assert first == second == "c-abc"


async def test_get_or_create_empty_hint_generates_new_id():
    # 空 hint 视为未提供,ch01 语义(req.conversation_id or 新 id)保持不变
    store = InMemorySessionStore()
    cid = await store.get_or_create("", "u1")
    assert cid.startswith("c-")
