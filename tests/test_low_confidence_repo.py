# tests/test_low_confidence_repo.py
"""low_confidence_questions 入池:repo 语义 + sink best-effort。"""
import logging
from contextlib import asynccontextmanager

import pytest
import sqlalchemy as sa
from sqlalchemy import text

from app.db.models import LowConfidenceQuestionORM
from app.repositories.low_confidence import LowConfidenceRepo
from app.services.low_confidence_sink import make_low_conf_sink


@pytest.fixture
async def clean_lc_tables(session_factory):
    """入池表隔离:每测试前清空(persistent DB 共享,同 conftest clean_knowledge_tables 惯例)。"""
    async with session_factory() as s:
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
    await sink("你们公司注册在哪", "retrieval_low_conf", "零召回", "c-1")
    async with clean_lc_tables() as s:
        rows = (await s.execute(sa.select(LowConfidenceQuestionORM))).scalars().all()
    assert len(rows) == 1
    row = rows[0]                                    # 四位置参顺序钉:原话/入口/原因/会话
    assert (row.raw_question, row.source, row.reason) == ("你们公司注册在哪", "retrieval_low_conf", "零召回")
    assert row.conversation_id is None               # "c-1" 非 DB 数字串 → 落 NULL(InMemory 形态)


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
        await sink("q", "self_check", "r")     # 不抛
    assert any("入池失败" in r.getMessage() and "db down" in r.getMessage() for r in caplog.records)
