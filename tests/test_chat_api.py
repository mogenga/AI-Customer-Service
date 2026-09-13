# tests/test_chat_api.py
# 注:路由层断连兜底(gen finally 中 aclose)无法经 httpx ASGITransport 模拟 ——
# 该传输在客户端提前退出时仍把 app 跑完,断连不会到达应用。
# 服务层断连契约已由 tests/test_chat_service.py::test_client_disconnect_saves_partial_reply 钉住;
# 路由层兜底由 T8 规格评审以直接探针验证(弃 aclose → 历史 2 条 vs 0 条)。
import json

import httpx

from app.core.config import Settings
from app.main import create_app
from tests.fakes import ScriptedChatModel


def _settings():
    return Settings(
        _env_file=None,  # 封闭化:防真实 .env 串味
        llm_base_url="https://api.deepseek.com",
        llm_api_key="sk-test",
        llm_model="deepseek-chat",
    )


async def _read_sse_events(resp: httpx.Response) -> list[dict]:
    events = []
    async for line in resp.aiter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


async def test_sse_event_sequence_meta_deltas_done():
    app = create_app(_settings(), chat_model=ScriptedChatModel(pieces=["您", "\n好"]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            assert resp.headers["cache-control"] == "no-cache"
            assert resp.headers["x-accel-buffering"] == "no"
            events = await _read_sse_events(resp)
    types = [e["type"] for e in events]
    assert types[0] == "meta" and types[-1] == "done"
    assert events[0]["model"] == "deepseek-chat"
    assert types.count("delta") == 2
    deltas = [e["content"] for e in events if e["type"] == "delta"]
    assert "".join(deltas) == "您\n好"


async def test_new_conversation_gets_generated_id():
    # 不带 conversation_id → cid 由存储层 get_or_create(None, "guest") 生成(InMemory:c- + 12 位 hex)
    app = create_app(_settings(), chat_model=ScriptedChatModel(pieces=["ok"]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            events = await _read_sse_events(resp)
    assert events[0]["type"] == "meta"
    assert events[0]["conversation_id"].startswith("c-")
    assert len(events[0]["conversation_id"]) == len("c-") + 12


async def test_unknown_conversation_id_treated_as_new_session():
    app = create_app(_settings(), chat_model=ScriptedChatModel(pieces=["ok"]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream(
            "POST", "/api/chat", json={"conversation_id": "c-given", "message": "你好"}
        ) as resp:
            events = await _read_sse_events(resp)
    assert events[0]["conversation_id"] == "c-given"  # 沿用客户端 id,不 404


async def test_empty_message_422():
    app = create_app(_settings(), chat_model=ScriptedChatModel(pieces=["ok"]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/chat", json={"message": ""})
    assert resp.status_code == 422


async def test_upstream_down_before_first_chunk_502():
    app = create_app(_settings(), chat_model=ScriptedChatModel(pieces=["x"], fail_at=0))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/chat", json={"message": "你好"})
    assert resp.status_code == 502
    assert "上游" in resp.json()["detail"]


async def test_empty_stream_still_emits_meta_and_done():
    # 上游零产出(空 chunk 被服务层过滤)→ first=None 分支:仍 200,meta+done,而非 502
    app = create_app(_settings(), chat_model=ScriptedChatModel(pieces=[""]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            assert resp.status_code == 200
            events = await _read_sse_events(resp)
    assert [e["type"] for e in events] == ["meta", "done"]


async def test_midstream_error_emits_error_event_then_closes():
    app = create_app(_settings(), chat_model=ScriptedChatModel(pieces=["部", "\n分", "爆"], fail_at=2))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            events = await _read_sse_events(resp)
    types = [e["type"] for e in events]
    assert types == ["meta", "delta", "delta", "error"]
    assert "中断" in events[-1]["message"]


async def test_two_rounds_share_history_via_service():
    store_holder: dict = {}

    app = create_app(_settings(), chat_model=ScriptedChatModel(pieces=["一"]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream(
            "POST", "/api/chat", json={"conversation_id": "c-x", "message": "第一问"}
        ) as resp:
            await _read_sse_events(resp)
        store_holder["store"] = app.state.store
        assert len(await store_holder["store"].get_history("c-x")) == 2
        async with client.stream(
            "POST", "/api/chat", json={"conversation_id": "c-x", "message": "第二问"}
        ) as resp:
            await _read_sse_events(resp)
        assert len(await store_holder["store"].get_history("c-x")) == 4  # 4 条 = 两轮 Human+AI
