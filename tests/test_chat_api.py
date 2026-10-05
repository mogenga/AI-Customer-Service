# tests/test_chat_api.py
# 注:路由层断连兜底(gen finally 中 aclose)无法经 httpx ASGITransport 模拟 ——
# 该传输在客户端提前退出时仍把 app 跑完,断连不会到达应用。
# 服务层断连契约已由 tests/test_chat_service.py::test_client_disconnect_saves_partial_reply 钉住;
# 路由层兜底由 T8 规格评审以直接探针验证(弃 aclose → 历史 2 条 vs 0 条)。
import json

import httpx
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from app.core.config import Settings
from app.main import create_app
from app.services.session_store import InMemorySessionStore
from tests.fakes import ScriptedChatModel


def _settings():
    return Settings(
        _env_file=None,  # 封闭化:防真实 .env 串味
        llm_base_url="https://api.deepseek.com",
        llm_api_key="sk-test",
        llm_model="deepseek-chat",
    )


@tool
async def fake_query(query: str) -> str:
    """假查询。Args: query: 任意词"""
    return "查询结果:顺丰已发货"


class RecordingUserStore(InMemorySessionStore):
    """记录 get_or_create 收到的 user_id:验证路由层入参透传(不窥 _users 私有结构)。"""

    def __init__(self) -> None:
        super().__init__()
        self.seen_user_ids: list[str] = []

    async def get_or_create(self, cid_hint: str | None, user_id: str) -> str:
        self.seen_user_ids.append(user_id)
        return await super().get_or_create(cid_hint, user_id)


class NumericIdStore(InMemorySessionStore):
    """模拟 ch02 真实形态:cid 来自 DB 自增主键(数字串),非 InMemory 的 c- + hex。"""

    def __init__(self) -> None:
        super().__init__()
        self._next_id = 1001

    async def get_or_create(self, cid_hint: str | None, user_id: str) -> str:
        # 仅 cid_hint 为空时发数字;带非数字 id 续聊仍原样回显——本组用例不测续聊
        if not cid_hint:
            cid_hint = str(self._next_id)
            self._next_id += 1
        return await super().get_or_create(cid_hint, user_id)


def _app(model, store=None, tools_builder=None):
    """create_app 注入形态:store 缺省 InMemory(不建引擎、lifespan 不 ping,DB 零依赖)。"""
    return create_app(
        _settings(),
        chat_model=model,
        store=store or InMemorySessionStore(),
        tools_builder=tools_builder,
    )


async def _read_sse_events(resp: httpx.Response) -> list[dict]:
    events = []
    async for line in resp.aiter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


async def test_sse_event_sequence_meta_deltas_done():
    app = _app(ScriptedChatModel(pieces=["您", "\n好"]))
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
    app = _app(ScriptedChatModel(pieces=["ok"]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            events = await _read_sse_events(resp)
    assert events[0]["type"] == "meta"
    assert events[0]["conversation_id"].startswith("c-")
    assert len(events[0]["conversation_id"]) == len("c-") + 12


async def test_unknown_conversation_id_treated_as_new_session():
    app = _app(ScriptedChatModel(pieces=["ok"]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream(
            "POST", "/api/chat", json={"conversation_id": "c-given", "message": "你好"}
        ) as resp:
            events = await _read_sse_events(resp)
    assert events[0]["conversation_id"] == "c-given"  # 沿用客户端 id,不 404


async def test_empty_message_422():
    app = _app(ScriptedChatModel(pieces=["ok"]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/chat", json={"message": ""})
    assert resp.status_code == 422


async def test_upstream_down_before_first_chunk_502():
    app = _app(ScriptedChatModel(pieces=["x"], fail_at=0))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/chat", json={"message": "你好"})
    assert resp.status_code == 502
    assert "上游" in resp.json()["detail"]


async def test_empty_stream_still_emits_meta_and_done():
    # 上游零产出(空 chunk 被服务层过滤)→ first=None 分支:仍 200,meta+done,而非 502
    app = _app(ScriptedChatModel(pieces=[""]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            assert resp.status_code == 200
            events = await _read_sse_events(resp)
    assert [e["type"] for e in events] == ["meta", "done"]


async def test_midstream_error_emits_error_event_then_closes():
    app = _app(ScriptedChatModel(pieces=["部", "\n分", "爆"], fail_at=2))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            events = await _read_sse_events(resp)
    types = [e["type"] for e in events]
    assert types == ["meta", "delta", "delta", "error"]
    assert "中断" in events[-1]["message"]


async def test_two_rounds_share_history_via_service():
    store_holder: dict = {}

    app = _app(ScriptedChatModel(pieces=["一"]))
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


# ── ch02 T11:user_id 入参、tool 状态帧透传、cid 来自存储层 ──────────────────────────


async def test_tool_path_sse_frame_order_and_user_id_passthrough():
    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[{"id": "call_1", "name": "fake_query", "args": {"query": "订单 1001"}}]),
        AIMessage(content="您的订单已由顺丰发出"),
    ])
    store = RecordingUserStore()
    app = _app(model, store, tools_builder=lambda cid, user_message=None: [fake_query])
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream(
            "POST", "/api/chat", json={"message": "订单 1001 到哪了", "user_id": "guest-abc"}
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            events = await _read_sse_events(resp)

    meta = events[0]
    assert meta["type"] == "meta"
    assert meta["model"] == "deepseek-chat"
    assert meta["conversation_id"]                     # 由存储层产生,路由原样回传
    assert [e["type"] for e in events] == ["meta", "tool", "tool", "delta", "done"]
    assert events[1] == {"type": "tool", "name": "fake_query", "status": "running"}
    assert events[2] == {"type": "tool", "name": "fake_query", "status": "done", "ok": True}
    assert [e["content"] for e in events if e["type"] == "delta"] == ["您的订单已由顺丰发出"]
    assert store.seen_user_ids == ["guest-abc"]        # user_id 经路由透传到存储层


async def test_meta_conversation_id_is_numeric_when_store_generates_numbers():
    # cid 形态由存储层决定:路由不该假设 c- 前缀(DB 自增主键的数字串同样原样回传)
    app = _app(ScriptedChatModel(pieces=["ok"]), NumericIdStore())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            events = await _read_sse_events(resp)
    assert events[0]["type"] == "meta"
    assert events[0]["conversation_id"] == "1001"  # 数字串原样回传,路由不假设 c- 前缀


async def test_missing_user_id_defaults_to_guest():
    store = RecordingUserStore()
    app = _app(ScriptedChatModel(pieces=["ok"]), store)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            assert resp.status_code == 200
            events = await _read_sse_events(resp)
    assert events[0]["type"] == "meta"
    assert events[0]["conversation_id"]
    assert store.seen_user_ids == ["guest"]


async def test_store_unavailable_returns_503(monkeypatch):
    # T5 评审挂账:ensure_conversation 抛错 → 503(而非未处理 500);patch 类方法,实例查找走类
    async def boom(self, cid_hint, user_id):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(InMemorySessionStore, "get_or_create", boom)
    app = _app(ScriptedChatModel(pieces=["ok"]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/chat", json={"message": "你好"})
    assert resp.status_code == 503
    assert "会话存储不可用" in resp.json()["detail"]
    assert "connection refused" in resp.json()["detail"]


# ── ch02 T12:应用装配(DB 事实源)+ user_id 长度上限 ─────────────────────────────────


async def test_oversized_user_id_422():
    # user_id 上限 64(conversations.user_id 列宽 String(64)):超长在入口 422,
    # 而不是漏到存储层炸成误导性 503「会话存储不可用」
    app = _app(ScriptedChatModel(pieces=["ok"]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/chat", json={"message": "你好", "user_id": "u" * 65})
        assert resp.status_code == 422
        assert "user_id" in resp.text

        boundary = await client.post("/api/chat", json={"message": "你好", "user_id": "u" * 64})
        assert boundary.status_code == 200  # 64 字符恰好卡线,放行

