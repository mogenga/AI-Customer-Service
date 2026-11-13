# tests/test_low_confidence_repo.py
"""low_confidence_questions 入池:repo 语义 + sink best-effort。"""
import logging
from contextlib import asynccontextmanager

import pytest
import sqlalchemy as sa
from sqlalchemy import text

from app.db.models import LowConfidenceQuestionORM
from app.repositories.conversations import ConversationRepo
from app.repositories.low_confidence import LowConfidenceRepo
from app.services.low_confidence_sink import make_low_conf_sink


@pytest.fixture
async def clean_lc_tables(session_factory):
    """入池表隔离:每测试前清空(persistent DB 共享,同 conftest clean_knowledge_tables 惯例)。

    警告:low_confidence_questions 是 ch09 数据飞轮的输入、T20 的验收数据——跑过本文件即被清空,
    对演示库慎跑(同 conftest clean_knowledge_tables 的提醒)。
    """
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.commit()
    yield session_factory


@pytest.mark.integration
async def test_insert_returns_id_and_persists(clean_lc_tables):
    async with clean_lc_tables() as s:
        repo = LowConfidenceRepo(s)
        rid = await repo.insert(conversation_id=None, raw_question="量子猫砂盆怎么退",
                                source="self_check", reason="证据不足自评拒答")
        rows = (await s.execute(sa.select(LowConfidenceQuestionORM))).scalars().all()
    assert rid >= 1 and len(rows) == 1
    assert rows[0].raw_question == "量子猫砂盆怎么退"
    assert rows[0].source == "self_check"
    assert rows[0].conversation_id is None


@pytest.mark.integration
async def test_sink_writes_via_repo(clean_lc_tables):
    sink = make_low_conf_sink(clean_lc_tables)
    assert await sink("你们公司注册在哪", "retrieval_low_conf", "零召回", "c-1") is True
    async with clean_lc_tables() as s:
        rows = (await s.execute(sa.select(LowConfidenceQuestionORM))).scalars().all()
    assert len(rows) == 1
    row = rows[0]                                    # 四位置参顺序钉:原话/入口/原因/会话
    assert (row.raw_question, row.source, row.reason) == ("你们公司注册在哪", "retrieval_low_conf", "零召回")
    assert row.conversation_id is None               # "c-1" 非 DB 数字串 → 落 NULL(InMemory 形态)


@pytest.mark.integration
async def test_sink_links_numeric_conversation_id(clean_lc_tables):
    """生产形态:main 只在有 engine 时建 sink,流经的 cid 全是 DB 数字串 → 必须真落 int。

    顺带覆盖 FK:cid 先在 conversations 建行,不然插入被 FK 拒、静默只剩 warn 丢行。
    """
    async with clean_lc_tables() as s:
        cid = await ConversationRepo(s).get_or_create(None, "test-t2")
    sink = make_low_conf_sink(clean_lc_tables)
    await sink("q1", "self_check", "r", str(cid))   # DB 数字串形态(T10 传参)
    await sink("q2", "self_check", "r", cid)        # 未来调用方直接持 int 形态
    async with clean_lc_tables() as s:
        rows = (await s.execute(
            sa.select(LowConfidenceQuestionORM).order_by(LowConfidenceQuestionORM.id.asc())
        )).scalars().all()
    assert [r.raw_question for r in rows] == ["q1", "q2"]
    assert all(r.conversation_id == cid for r in rows)


async def test_sink_passes_original_question_keyword(monkeypatch):
    """G4:original_question 是 keyword-only 透传口——检索闸传用户原话、repo.insert 收到;
    不传时默认 None(原 4 位置参调用形态原样兼容)。不触库:假工厂 + 捕获 insert 实参。"""
    captured: dict = {}

    async def fake_insert(self, **kw):
        captured.update(kw)
        return 1

    @asynccontextmanager
    async def dummy_factory():
        yield None

    monkeypatch.setattr("app.services.low_confidence_sink.LowConfidenceRepo.insert", fake_insert)
    sink = make_low_conf_sink(dummy_factory)
    await sink("代写论文", "retrieval_low_conf", "零召回", "c-1",
               original_question="能帮我代写论文吗")
    assert captured == {"conversation_id": None, "raw_question": "代写论文",
                        "source": "retrieval_low_conf", "reason": "零召回",
                        "original_question": "能帮我代写论文吗",
                        "retrieved_chunks": None}

    captured.clear()
    await sink("q", "self_check", "r")             # 旧四位置参形态:不传 → None
    assert captured["original_question"] is None


async def test_sink_passes_snapshot_and_calls_on_new(monkeypatch):
    """ch09 T3:retrieved_chunks 原样透传到 repo.insert;on_new 在插库成功后收到主键;
    插库失败 → on_new 不触发且 sink 不抛。不触库:假工厂 + 捕获 insert 实参。"""
    captured: dict = {}
    new_ids: list[int] = []

    async def fake_insert(self, **kw):
        captured.update(kw)
        return 42

    @asynccontextmanager
    async def dummy_factory():
        yield None

    sink = make_low_conf_sink(dummy_factory, on_new=new_ids.append)
    monkeypatch.setattr("app.services.low_confidence_sink.LowConfidenceRepo.insert", fake_insert)
    snapshot = [{"n": 1, "chunk_id": 7, "section_path": "退换货", "question": "怎么退",
                 "answer": "七天无理由", "score": 0.42}]
    assert await sink("怎么退", "retrieval_low_conf", "零召回", "c-1",
                      original_question="我想退货怎么操作", retrieved_chunks=snapshot) is True
    assert captured["retrieved_chunks"] == snapshot
    assert new_ids == [42]

    async def boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr("app.services.low_confidence_sink.LowConfidenceRepo.insert", boom)
    assert await sink("q", "self_check", "r") is False   # I1:吞掉的失败要回报 False
    assert new_ids == [42]                         # 插库失败 → on_new 不调用


async def test_sink_on_new_failure_does_not_propagate(caplog, monkeypatch):
    """on_new 是旁路回调:自身抛错时 sink 只 WARN 并正常返回(行已入库,回调失败无关主流程)。"""
    async def fake_insert(self, **kw):
        return 7

    @asynccontextmanager
    async def dummy_factory():
        yield None

    def boom_on_new(row_id: int) -> None:
        raise RuntimeError("flywheel down")

    monkeypatch.setattr("app.services.low_confidence_sink.LowConfidenceRepo.insert", fake_insert)
    sink = make_low_conf_sink(dummy_factory, on_new=boom_on_new)
    with caplog.at_level(logging.WARNING):
        await sink("q", "self_check", "r")         # 不抛
    assert any("回调失败" in r.getMessage() and "flywheel down" in r.getMessage()
               for r in caplog.records)


async def test_sink_swallows_errors(caplog, monkeypatch):
    """sink 是 best-effort:写池失败绝不打断对话/工具主流程,只 warn。

    假 session_factory + 爆炸 insert:确保异常真出自 insert 且被吞——若像计划初稿那样传
    None factory,抛点落在 `session_factory()` 调用本身,monkeypatch 形同虚设。
    """
    async def boom(*a, **k):
        raise RuntimeError("db down")

    @asynccontextmanager
    async def dummy_factory():
        yield None

    sink = make_low_conf_sink(dummy_factory)
    monkeypatch.setattr("app.services.low_confidence_sink.LowConfidenceRepo.insert", boom)
    with caplog.at_level(logging.WARNING):
        ok = await sink("q", "self_check", "r")    # 不抛
    assert ok is False                              # I1:失败要能被调用方看见
    assert any("入池失败" in r.getMessage() and "db down" in r.getMessage() for r in caplog.records)
