# tests/test_chat_api.py
# /api/chat 端到端(ch05:LangGraph 图是唯一编排)。
# 注:路由层断连兜底(gen finally 中 aclose)无法经 httpx ASGITransport 模拟 ——
# 该传输在客户端提前退出时仍把 app 跑完,断连不会到达应用。
# 服务层断连契约已由 tests/test_graph_service.py::test_aborted_stream_saves_partial_text 钉住;
# 路由层兜底由 T8 规格评审以直接探针验证(弃 aclose → 历史 2 条 vs 0 条)。
#
# 模型注入形态:意图识别与主力 Agent 缺省共用注入的 chat_model,scripted 按拓扑次序
# 消费——意图 JSON → 回复(先例:test_graph_builder::test_intent_llm_defaults_to_llm);
# 上游失败语义用例(502/中途断流)经 intent_model 显式分模型,让意图照常成功、只在
# Agent 的 astream 上炸——单脚本形态做不到「意图成功 + 回复段炸」(fail_at 对两条路同效)。
import json

import httpx
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from app.core.config import Settings
from app.graph.prompts import CHITCHAT_REPLY, FALLBACK_REPLY
from app.graph.state import Toolkit
from app.main import create_app
from app.services.session_store import InMemorySessionStore
from tests.fakes import ScriptedChatModel


def _settings(**overrides):
    return Settings(
        _env_file=None,  # 封闭化:防真实 .env 串味
        llm_base_url="https://api.deepseek.com",
        llm_api_key="sk-test",
        llm_model="deepseek-chat",
        **overrides,
    )


def _intent(intent: str) -> ScriptedChatModel:
    """意图 fake:单条八类 JSON 含 confidence(classify_intent 走 ainvoke 消费)。"""
    return ScriptedChatModel(scripted=[AIMessage(content=f'{{"intent": "{intent}", "confidence": 0.9}}')])


@tool("query_order")
async def fake_query_order(order_id: str) -> str:
    """查询订单(单测假件)。Args: order_id: 订单号"""
    return json.dumps({"order_id": order_id, "status": "已发货"}, ensure_ascii=False)


def make_fake_query_faq(payload: str):
    """@tool 包固定出参假检索(先例:tests/test_graph_builder.py 同调用面)。"""

    @tool
    async def fake_query_faq(keyword: str, category: str = "") -> str:
        """固定出参的假检索工具(单测用)。"""
        return payload

    return fake_query_faq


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


def _app(chat_model, store=None, toolkit_builder=None, intent_model=None, settings=None):
    """create_app 注入形态:store 缺省 InMemory(不建引擎、lifespan 不 ping,DB 零依赖)。"""
    return create_app(
        settings or _settings(),
        chat_model=chat_model,
        intent_model=intent_model,
        store=store or InMemorySessionStore(),
        toolkit_builder=toolkit_builder,
    )


async def _read_sse_events(resp: httpx.Response) -> list[dict]:
    events = []
    async for line in resp.aiter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


async def test_sse_chitchat_frame_sequence_meta_reply_done():
    # 闲聊题:意图 JSON → 闲聊路不进 LLM,固定话术一帧 reply 流完(模板路零 delta)
    app = _app(ScriptedChatModel(scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            assert resp.headers["cache-control"] == "no-cache"
            assert resp.headers["x-accel-buffering"] == "no"
            events = await _read_sse_events(resp)
    assert [e["type"] for e in events] == ["meta", "reply", "done"]
    assert events[0]["model"] == "deepseek-chat"
    assert events[1] == {"type": "reply", "text": CHITCHAT_REPLY, "kind": "chitchat"}


async def test_new_conversation_gets_generated_id():
    # 不带 conversation_id → cid 由存储层 get_or_create(None, "guest") 生成(InMemory:c- + 12 位 hex)
    app = _app(ScriptedChatModel(scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            events = await _read_sse_events(resp)
    assert events[0]["type"] == "meta"
    assert events[0]["conversation_id"].startswith("c-")
    assert len(events[0]["conversation_id"]) == len("c-") + 12


async def test_unknown_conversation_id_treated_as_new_session():
    app = _app(ScriptedChatModel(scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream(
            "POST", "/api/chat", json={"conversation_id": "c-given", "message": "你好"}
        ) as resp:
            events = await _read_sse_events(resp)
    assert events[0]["conversation_id"] == "c-given"  # 沿用客户端 id,不 404


async def test_empty_message_422():
    app = _app(ScriptedChatModel(scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/chat", json={"message": ""})
    assert resp.status_code == 422


async def test_chat_rejects_overlong_input():
    """D12:入口第一件事按 count_tokens 判超长(max_user_input_tokens=10 压小构造),
    超 → 400「消息过长…请拆开说」且不触存储层;原话一字不截,不让超长句进图。"""
    store = RecordingUserStore()
    app = _app(ScriptedChatModel(scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')]),
               store=store, settings=_settings(max_user_input_tokens=10))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        overlong = await client.post("/api/chat", json={"message": "你好" * 20})   # 约 40 token
        assert overlong.status_code == 400
        detail = overlong.json()["detail"]
        assert "请拆开说" in detail
        assert "上限 10" in detail                       # 上限值原样回显,便于用户理解
        assert store.seen_user_ids == []                 # 先于 ensure_conversation,不碰存储

        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            assert resp.status_code == 200               # 正常长度照常 200
            events = await _read_sse_events(resp)
    assert [e["type"] for e in events] == ["meta", "reply", "done"]


async def test_upstream_down_before_first_chunk_502():
    # 意图路照常成功(intent_model 单独 fake),Agent 的 astream 建连即炸 → 502;
    # 502 阶段异常穿透服务生成器,首事件前路由层直接回传状态码
    app = _app(ScriptedChatModel(pieces=["x"], fail_at=0), intent_model=_intent("物流"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/chat", json={"message": "你好"})
    assert resp.status_code == 502
    assert "上游" in resp.json()["detail"]


async def test_empty_stream_still_emits_meta_and_done():
    # 上游零产出(空 chunk 吐不出 delta)→ first=None 分支:仍 200,meta+done,而非 502
    app = _app(ScriptedChatModel(pieces=[""]), intent_model=_intent("物流"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            assert resp.status_code == 200
            events = await _read_sse_events(resp)
    assert [e["type"] for e in events] == ["meta", "done"]


async def test_midstream_error_emits_error_event_then_closes():
    # 意图成功、Agent 流到第三块前炸:已流出的 delta 先到,error 事件正常收流
    app = _app(ScriptedChatModel(pieces=["部", "\n分", "爆"], fail_at=2),
               intent_model=_intent("物流"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            events = await _read_sse_events(resp)
    types = [e["type"] for e in events]
    assert types == ["meta", "delta", "delta", "error"]
    assert "中断" in events[-1]["message"]


async def test_two_rounds_share_history_via_store():
    # 同一会话两轮:每轮 log_turn 落库,store 历史 2 → 4(完整两轮 Human+AI,零重复)
    model = ScriptedChatModel(scripted=[
        AIMessage(content='{"intent": "物流", "confidence": 0.9}'),
        AIMessage(content="第一批已发货~"),
        AIMessage(content='{"intent": "物流", "confidence": 0.9}'),
        AIMessage(content="第二批也发货了~"),
    ])
    app = _app(model)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream(
            "POST", "/api/chat", json={"conversation_id": "c-x", "message": "第一问"}
        ) as resp:
            await _read_sse_events(resp)
        assert len(await app.state.store.get_history("c-x")) == 2
        async with client.stream(
            "POST", "/api/chat", json={"conversation_id": "c-x", "message": "第二问"}
        ) as resp:
            await _read_sse_events(resp)
        assert len(await app.state.store.get_history("c-x")) == 4  # 4 条 = 两轮 Human+AI


# ── user_id 入参、tool 状态帧透传、cid 来自存储层 ─────────────────────────────────


async def test_business_path_tool_frames_and_user_id_passthrough():
    # 业务题(scripted 次序:意图 JSON → 申请单 → 收敛):meta→tool(running/done)→delta→done;
    # 假 toolkit 的 query_order 能被真调,即 toolkit 经 config 流到了 agent/tools 两节点
    model = ScriptedChatModel(scripted=[
        AIMessage(content='{"intent": "物流", "confidence": 0.9}'),
        AIMessage(content="", tool_calls=[
            {"id": "call_1", "name": "query_order", "args": {"order_id": "1001"}}]),
        AIMessage(content="您的订单已由顺丰发出"),
    ])
    store = RecordingUserStore()

    async def _toolkit(cid, msg):
        return Toolkit([fake_query_order], None, None)

    app = _app(model, store, toolkit_builder=_toolkit)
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
    assert events[1] == {"type": "tool", "name": "query_order", "status": "running"}
    assert events[2] == {"type": "tool", "name": "query_order", "status": "done", "ok": True}
    assert [e["content"] for e in events if e["type"] == "delta"] == ["您的订单已由顺丰发出"]
    assert store.seen_user_ids == ["guest-abc"]        # user_id 经路由透传到存储层


async def test_knowledge_sources_frame_precedes_delta():
    # 知识路放行(T7 Minor② 端到端钉):检索命中 → sources 帧必须出现在 delta 之前
    evidence = [{"question": "退货政策是什么", "answer": "7 天无理由退货", "score": 0.87}]
    query_faq = make_fake_query_faq(json.dumps({"results": evidence}, ensure_ascii=False))
    model = ScriptedChatModel(scripted=[
        AIMessage(content='{"intent": "商品咨询", "confidence": 0.9}'),
        AIMessage(content="咱家支持 7 天无理由退货,亲~ [1]"),
    ])

    async def _toolkit(cid, msg):
        return Toolkit([], query_faq, None)

    app = _app(model, toolkit_builder=_toolkit)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream(
            "POST", "/api/chat", json={"message": "退货政策是什么"}
        ) as resp:
            events = await _read_sse_events(resp)

    assert [e["type"] for e in events] == ["meta", "sources", "delta", "done"]
    cid = events[0]["conversation_id"]
    assert events[1] == {"type": "sources", "conversation_id": cid, "items": evidence}
    assert [e["content"] for e in events if e["type"] == "delta"] == ["咱家支持 7 天无理由退货,亲~ [1]"]


async def test_knowledge_gate_falls_back_with_low_conf_frame():
    # 知识路拦截(零召回):拒答话术 reply(fallback) 一帧流完,随后 low_conf 信号帧;不进 Agent
    query_faq = make_fake_query_faq('{"hint": "检索证据不足,请告知用户暂无法回答"}')

    async def _toolkit(cid, msg):
        return Toolkit([], query_faq, None)

    app = _app(ScriptedChatModel(scripted=[AIMessage(content='{"intent": "商品咨询", "confidence": 0.9}')]),
               toolkit_builder=_toolkit)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream(
            "POST", "/api/chat", json={"message": "代写论文能做吗"}
        ) as resp:
            events = await _read_sse_events(resp)

    assert [e["type"] for e in events] == ["meta", "reply", "low_conf", "done"]
    assert events[1] == {"type": "reply", "text": FALLBACK_REPLY, "kind": "fallback"}
    assert events[2]["source"] == "retrieval_low_conf"
    assert events[2]["conversation_id"] == events[0]["conversation_id"]


async def test_meta_conversation_id_is_numeric_when_store_generates_numbers():
    # cid 形态由存储层决定:路由不该假设 c- 前缀(DB 自增主键的数字串同样原样回传)
    app = _app(ScriptedChatModel(scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')]),
               NumericIdStore())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            events = await _read_sse_events(resp)
    assert events[0]["type"] == "meta"
    assert events[0]["conversation_id"] == "1001"  # 数字串原样回传,路由不假设 c- 前缀


async def test_missing_user_id_defaults_to_guest():
    store = RecordingUserStore()
    app = _app(ScriptedChatModel(scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')]), store)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream("POST", "/api/chat", json={"message": "你好"}) as resp:
            assert resp.status_code == 200
            events = await _read_sse_events(resp)
    assert events[0]["type"] == "meta"
    assert events[0]["conversation_id"]
    assert store.seen_user_ids == ["guest"]


async def test_store_unavailable_returns_503(monkeypatch):
    # ensure_conversation 抛错 → 503(而非未处理 500);patch 类方法,实例查找走类
    async def boom(self, cid_hint, user_id):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(InMemorySessionStore, "get_or_create", boom)
    app = _app(ScriptedChatModel(scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/chat", json={"message": "你好"})
    assert resp.status_code == 503
    assert "会话存储不可用" in resp.json()["detail"]
    assert "connection refused" in resp.json()["detail"]


# ── user_id 长度上限 ──────────────────────────────────────────────────────────────


async def test_oversized_user_id_422():
    # user_id 上限 64(conversations.user_id 列宽 String(64)):超长在入口 422,
    # 而不是漏到存储层炸成误导性 503「会话存储不可用」
    app = _app(ScriptedChatModel(scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/chat", json={"message": "你好", "user_id": "u" * 65})
        assert resp.status_code == 422
        assert "user_id" in resp.text

        boundary = await client.post("/api/chat", json={"message": "你好", "user_id": "u" * 64})
        assert boundary.status_code == 200  # 64 字符恰好卡线,放行


# ── ch06 订单卡片 resume(spec §6.2)───────────────────────────────────────────────


_AFTER_SALES_OPTIONS = [
    {"order_id": "1001", "title": "真无线降噪耳机", "status": "已签收",
     "amount": "¥599.00", "signed_at": "2026-10-15 14:30"},
    {"order_id": "1002", "title": "104键机械键盘", "status": "运输中",
     "amount": "¥658.00", "signed_at": None},
]


def make_fake_after_sales_retrieve(payload: str):
    """固定出参的多查询假检索(先例:tests/test_graph_builder.py 同调用面)。"""

    @tool("after_sales_retrieve")
    async def fake_after_sales_retrieve(queries: list[str]) -> str:
        """多查询政策检索(单测假件)。"""
        return payload

    return fake_after_sales_retrieve


def _after_sales_toolkit(asr_tool):
    """订单卡片场景的假工具包:query_order 供取单节点,order_options 供卡片 interrupt。"""
    async def _builder(cid, msg):
        return Toolkit([fake_query_order], None, None, asr_tool, _AFTER_SALES_OPTIONS)
    return _builder


async def test_resume_after_order_options_completes_turn():
    # 暂停轮:售后题无单号 → meta→order_options→done(零落库,挂起不是结束);
    # resume 点选 1001 → stream_resume 续跑:sources→delta→done,log_turn 落整轮
    evidence = [{"question": "退货条件", "answer": "签收后 7 天内可退", "score": 0.9, "n": 1}]
    asr = make_fake_after_sales_retrieve(json.dumps({"results": evidence}, ensure_ascii=False))
    app = _app(ScriptedChatModel(scripted=[AIMessage(content="订单 1001 支持 7 天无理由退货 [1]")]),
               intent_model=_intent("退款退货"),
               toolkit_builder=_after_sales_toolkit(asr))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream(
            "POST", "/api/chat", json={"conversation_id": "c-resume", "message": "我想退货"}
        ) as resp:
            assert resp.status_code == 200
            first = await _read_sse_events(resp)
        assert [e["type"] for e in first] == ["meta", "order_options", "done"]
        assert first[1] == {"type": "order_options", "conversation_id": "c-resume",
                            "items": _AFTER_SALES_OPTIONS}
        assert await app.state.store.get_history("c-resume") == []  # 暂停轮零落库

        async with client.stream(
            "POST", "/api/chat", json={"conversation_id": "c-resume", "message": "已选订单 1001",
                                       "resume": {"order_id": "1001"}}
        ) as resp:
            assert resp.status_code == 200
            events = await _read_sse_events(resp)
    assert [e["type"] for e in events] == ["meta", "sources", "delta", "done"]
    assert [e["content"] for e in events if e["type"] == "delta"] == [
        "订单 1001 支持 7 天无理由退货 [1]"]
    history = await app.state.store.get_history("c-resume")
    assert [type(m).__name__ for m in history] == ["HumanMessage", "AIMessage"]


async def test_resume_without_pending_interrupt_returns_409():
    # 全新 thread 没有「待定中断」可言 → 409(流开始前回传,detail 给前端直接展示)
    app = _app(ScriptedChatModel(scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/chat", json={"conversation_id": "c-stale",
                                                    "message": "已选订单 1001",
                                                    "resume": {"order_id": "1001"}})
    assert resp.status_code == 409
    assert resp.json()["detail"] == "订单选择已失效,请重新提问"


async def test_resume_without_conversation_id_returns_400():
    # resume 必填会话 id:没有 thread 就没有挂起轮,入口直接 400(不碰存储层)
    app = _app(ScriptedChatModel(scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/chat", json={"message": "已选订单 1001",
                                                    "resume": {"order_id": "1001"}})
    assert resp.status_code == 400
    assert "conversation_id" in resp.json()["detail"]


async def test_new_message_during_pause_discards_pending_and_answers():
    # 暂停中发不带 resume 的新消息(用户放弃选单)→ 服务层丢弃待定 thread 后按新轮处理:
    # 200 正常回答;被弃轮零落库,新轮 Human+AI 正常落库
    model = ScriptedChatModel(scripted=[
        AIMessage(content='{"intent": "退款退货", "confidence": 0.9}'),   # 首轮:挂订单卡片
        AIMessage(content='{"intent": "闲聊", "confidence": 0.9}'),       # 次轮:闲聊模板路
    ])
    app = _app(model, toolkit_builder=_after_sales_toolkit(None))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        async with client.stream(
            "POST", "/api/chat", json={"conversation_id": "c-pause", "message": "我想退货"}
        ) as resp:
            first = await _read_sse_events(resp)
        assert [e["type"] for e in first] == ["meta", "order_options", "done"]

        async with client.stream(
            "POST", "/api/chat", json={"conversation_id": "c-pause", "message": "算了,聊点别的"}
        ) as resp:
            assert resp.status_code == 200
            events = await _read_sse_events(resp)
    assert [e["type"] for e in events] == ["meta", "reply", "done"]
    assert events[1] == {"type": "reply", "text": CHITCHAT_REPLY, "kind": "chitchat"}
    assert len(await app.state.store.get_history("c-pause")) == 2  # 仅新轮 Human+AI
