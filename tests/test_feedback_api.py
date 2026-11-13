# tests/test_feedback_api.py
"""👎 反馈接口(ch09 T9):checkpoint 回捞快照 + 落池 + on_new 触发 + DB 失败 503。

路由级构造(直挂 create_feedback_router + ASGITransport,同 test_review_api 惯例);
假图只实现 aget_state(鸭子型,同 test_graph_service._FakeGraph)。真库用例挂
integration(先 docker compose up -d):每例前后清 low_confidence_questions,会话行
随用例建删(FK RESTRICT:先删落池行再删会话)。

警告:本文件会清空 low_confidence_questions(与 test_review_api 同款提醒)。
"""
import logging
import uuid

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import delete, select, text

import app.main
from app.api.routes_feedback import create_feedback_router
from app.core.config import Settings
from app.db.models import ConversationORM, LowConfidenceQuestionORM
from app.main import create_app
from app.repositories.conversations import ConversationRepo
from app.services.session_store import InMemorySessionStore
from tests.fakes import ScriptedChatModel

_SNAPSHOT_KEYS = ("n", "chunk_id", "section_path", "question", "answer", "score")
# 7 条乱序证据(外带一个 category 字段):回捞只留六字段、按 n 升序取前 5
EVIDENCE = [
    {"n": 3, "chunk_id": 30, "section_path": "售后 > 退货", "question": "退货怎么寄回",
     "answer": "按页面指引", "score": 0.8},
    {"n": 1, "chunk_id": 10, "section_path": "售后 > 运费", "question": "退货运费谁承担",
     "answer": "质量问题商家承担", "score": 0.91, "category": "faq"},
    {"n": 6, "chunk_id": 60, "section_path": "物流 > 时效", "question": "多久发货",
     "answer": "48 小时内", "score": 0.4},
    {"n": 2, "chunk_id": 20, "section_path": "售后 > 换货", "question": "怎么换货",
     "answer": "申请后寄回", "score": 0.55},
    {"n": 5, "chunk_id": 50, "section_path": "发票 > 开具", "question": "发票怎么开",
     "answer": "订单页申请", "score": 0.45},
    {"n": 4, "chunk_id": 40, "section_path": "会员 > 权益", "question": "会员有什么权益",
     "answer": "折扣与积分", "score": 0.5},
    {"n": 7, "chunk_id": 70, "section_path": "其他", "question": "还有吗", "answer": "无",
     "score": 0.2},
]
EXPECTED_SNAPSHOT = [
    {key: item.get(key) for key in _SNAPSHOT_KEYS}
    for item in sorted(EVIDENCE, key=lambda i: i["n"])[:5]
]


class _FakeGraph:
    """鸭子型假图:只实现 aget_state;记录每次 config,便于钉 thread_id 取值。"""

    def __init__(self, values: dict | None = None, error: Exception | None = None) -> None:
        self._values = values
        self._error = error
        self.calls: list[dict] = []

    async def aget_state(self, config):
        self.calls.append(config)
        if self._error is not None:
            raise self._error
        return type("Snapshot", (), {"values": dict(self._values or {})})()


def _client(session_factory, graph, on_new=None) -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(create_feedback_router(session_factory, graph, on_new=on_new))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


def _boom_factory(*_a, **_k):
    raise RuntimeError("db down")


@pytest.fixture
async def fb_db(session_factory):
    """每例前后清空落池表(警告见模块 docstring);topic_classifications 有 FK 指向落池表,先删。"""
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.commit()
    yield session_factory
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.commit()


@pytest.fixture
async def fb_conversation(fb_db):
    """真会话行:conversation_id 有 FK,数字串落 int 的用例必须先建行。"""
    async with fb_db() as s:
        cid = await ConversationRepo(s).get_or_create(None, f"u-fb-{uuid.uuid4().hex[:8]}")
    yield cid
    async with fb_db() as s:
        await s.execute(delete(LowConfidenceQuestionORM).where(
            LowConfidenceQuestionORM.conversation_id == cid))
        await s.execute(delete(ConversationORM).where(ConversationORM.id == cid))
        await s.commit()


async def _rows(factory) -> list[LowConfidenceQuestionORM]:
    async with factory() as s:
        return list((await s.execute(
            select(LowConfidenceQuestionORM).order_by(LowConfidenceQuestionORM.id.asc())
        )).scalars().all())


# ── checkpoint 回捞:命中 / 不命中 / 无证据 ──


@pytest.mark.integration
async def test_down_feedback_pools_with_checkpoint_snapshot(fb_db, fb_conversation):
    """快照 user_message 与 question 去空白后相等 → evidence 按 n 取前 5、只留六字段落库;
    行字段 source=user_feedback、raw/original_question 都是用户问题、cid 转 int。"""
    graph = _FakeGraph({"user_message": "  量子 猫砂盆能退吗 ", "evidence": EVIDENCE})
    async with _client(fb_db, graph) as http:
        r = await http.post("/api/feedback", json={
            "conversation_id": str(fb_conversation), "question": "量子猫砂盆能退吗"})

    assert r.status_code == 200
    assert r.json() == {"ok": True, "pooled": True}
    # 回捞按会话取最新 checkpoint;thread_id 就是前端带来的会话 id 串
    assert graph.calls == [{"configurable": {"thread_id": str(fb_conversation)}}]

    [row] = await _rows(fb_db)
    assert (row.conversation_id, row.source) == (fb_conversation, "user_feedback")
    assert (row.raw_question, row.original_question) == ("量子猫砂盆能退吗",) * 2
    assert row.reason == "用户反馈未解决"
    assert row.retrieved_chunks == EXPECTED_SNAPSHOT
    assert row.matched_review_id is None


@pytest.mark.integration
async def test_down_feedback_without_matching_turn_pools_without_snapshot(fb_db, fb_conversation):
    """checkpoint 已换轮(user_message 对不上)→ 照常落池,retrieved_chunks 为 NULL。"""
    graph = _FakeGraph({"user_message": "上一个问题", "evidence": EVIDENCE})
    async with _client(fb_db, graph) as http:
        r = await http.post("/api/feedback", json={
            "conversation_id": str(fb_conversation), "question": "量子猫砂盆能退吗"})

    assert r.status_code == 200
    assert r.json() == {"ok": True, "pooled": True}
    [row] = await _rows(fb_db)
    assert row.retrieved_chunks is None


@pytest.mark.integration
async def test_feedback_matching_turn_without_evidence_pools_without_snapshot(fb_db):
    """闲聊/投诉轮 graph 每轮种子 evidence=None:snapshot_evidence 吃 None 会 TypeError,
    回捞点必须 `or []` 兜住 → 照常落池、快照 NULL。"""
    graph = _FakeGraph({"user_message": "你好呀", "evidence": None})
    async with _client(fb_db, graph) as http:
        r = await http.post("/api/feedback", json={
            "conversation_id": "c-inmem", "question": "你好呀"})

    assert r.status_code == 200
    assert r.json() == {"ok": True, "pooled": True}
    [row] = await _rows(fb_db)
    assert row.retrieved_chunks is None
    assert row.conversation_id is None          # 非 DB 数字串 → NULL(同 sink 口径)


@pytest.mark.integration
async def test_feedback_checkpoint_failure_still_pools(fb_db, caplog):
    """aget_state 抛错(进程重启/checkpointer 故障)→ WARN 后照常落池,不回 5xx。"""
    caplog.set_level(logging.WARNING)
    graph = _FakeGraph(error=RuntimeError("checkpointer down"))
    async with _client(fb_db, graph) as http:
        r = await http.post("/api/feedback", json={
            "conversation_id": "c-inmem", "question": "量子猫砂盆能退吗"})

    assert r.status_code == 200
    assert r.json() == {"ok": True, "pooled": True}
    [row] = await _rows(fb_db)
    assert row.retrieved_chunks is None
    assert any("回捞" in rec.getMessage() for rec in caplog.records
               if rec.levelname == "WARNING")


@pytest.mark.integration
async def test_feedback_overlong_numeric_cid_pools_as_null(fb_db):
    """超长纯数字串(BIGINT 装不下;再长会撞 CPython int() 4300 位限制)按「其余」
    落 NULL,不炸 500——端点不鉴权,同 routes_conversations 评审结论。"""
    graph = _FakeGraph({"user_message": "量子猫砂盆能退吗", "evidence": None})
    async with _client(fb_db, graph) as http:
        r = await http.post("/api/feedback", json={
            "conversation_id": "9" * 5000, "question": "量子猫砂盆能退吗"})

    assert r.status_code == 200
    [row] = await _rows(fb_db)
    assert row.conversation_id is None


# ── 空问题(I3) ──


@pytest.mark.integration
async def test_feedback_rejects_blank_question(fb_db):
    """空串/纯空白问题 → 422,且不写任何落池行(否则飞轮永远「原话为空」跳过 = 毒行)。"""
    graph = _FakeGraph({"user_message": "", "evidence": None})
    async with _client(fb_db, graph) as http:
        empty = await http.post("/api/feedback", json={
            "conversation_id": "c-inmem", "question": ""})
        blanks = [await http.post("/api/feedback", json={
            "conversation_id": "c-inmem", "question": q}) for q in ("   ", "\n\t ", " 　 ")]

    assert empty.status_code == 422
    assert all(r.status_code == 422 for r in blanks)
    assert "question 不能为空" in blanks[0].json()["detail"]
    assert await _rows(fb_db) == []
    assert graph.calls == []          # 校验在回捞之前,不值得为毒行读 checkpoint


# ── DB 失败 / on_new ──


async def test_feedback_503_when_db_down():
    """落库失败 → 503 统一中文文案;未落库不触发飞轮回调(on_new 不调)。"""
    fired: list[int] = []
    async with _client(_boom_factory, _FakeGraph(), on_new=fired.append) as http:
        r = await http.post("/api/feedback", json={
            "conversation_id": "12", "question": "量子猫砂盆能退吗"})

    assert r.status_code == 503
    assert r.json()["detail"] == "反馈提交失败,请稍后重试"
    assert fired == []


@pytest.mark.integration
async def test_feedback_pool_triggers_flywheel_on_new(fb_db):
    """落池成功 → on_new 收到新行主键(飞轮据此触发,契约同 make_low_conf_sink)。"""
    fired: list[int] = []
    graph = _FakeGraph({"user_message": "量子猫砂盆能退吗", "evidence": None})
    async with _client(fb_db, graph, on_new=fired.append) as http:
        r = await http.post("/api/feedback", json={
            "conversation_id": "c-inmem", "question": "量子猫砂盆能退吗"})

    assert r.status_code == 200
    [row] = await _rows(fb_db)
    assert fired == [row.id]


@pytest.mark.integration
async def test_feedback_on_new_failure_only_warns(fb_db, caplog):
    """on_new 抛错只 WARN,响应仍 200(行已入库;飞轮是旁路)。"""
    caplog.set_level(logging.WARNING)

    def boom(_row_id: int) -> None:
        raise RuntimeError("processor down")

    graph = _FakeGraph({"user_message": "量子猫砂盆能退吗", "evidence": None})
    async with _client(fb_db, graph, on_new=boom) as http:
        r = await http.post("/api/feedback", json={
            "conversation_id": "c-inmem", "question": "量子猫砂盆能退吗"})

    assert r.status_code == 200
    assert r.json() == {"ok": True, "pooled": True}
    [row] = await _rows(fb_db)
    assert row.raw_question == "量子猫砂盆能退吗"
    assert any("回调" in rec.getMessage() for rec in caplog.records
               if rec.levelname == "WARNING")


# ── 装配:仅生产形态挂载 + on_new 绑同一份飞轮 ──


def _settings() -> Settings:
    return Settings(_env_file=None, llm_base_url="https://x", llm_api_key="k", llm_model="m")


def test_feedback_router_mounts_only_in_production(monkeypatch):
    """/api/feedback 仅生产形态挂载;传入的是服务层同一张图,on_new 绑 app.state.flywheel
    (spec D12 落池即触发)。InMemory 单测形态不挂、不构造路由。"""
    built: list[dict] = []
    real = app.main.create_feedback_router

    def spy(session_factory, graph, *, on_new=None):
        built.append({"graph": graph, "on_new": on_new})
        return real(session_factory, graph, on_new=on_new)

    monkeypatch.setattr(app.main, "create_feedback_router", spy)

    settings = _settings()
    production = create_app(settings, chat_model=ScriptedChatModel(pieces=["ok"]))
    assert "/api/feedback" in production.openapi()["paths"]
    assert len(built) == 1
    assert hasattr(built[0]["graph"], "aget_state")       # 回捞取 checkpoint 的编译图
    assert built[0]["on_new"] == production.state.flywheel.on_new

    in_memory = create_app(settings, chat_model=ScriptedChatModel(pieces=["ok"]),
                           store=InMemorySessionStore())
    assert "/api/feedback" not in in_memory.openapi()["paths"]
    assert len(built) == 1                                # InMemory 不构造(无 DB 通道)
