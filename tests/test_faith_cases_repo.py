# tests/test_faith_cases_repo.py
"""faith_cases 台账:uk_eval_id 一题一行;复发退回未解决;resolved_at 保留标复发。"""
from datetime import datetime

import pytest
import sqlalchemy as sa
from sqlalchemy import text

from app.db.models import FaithCaseORM
from app.repositories.faith_cases import FaithCasesRepo

CITATIONS_V1 = [{"n": 1, "chunk_id": 7, "section_path": "退货政策 > 退换货运费承担",
                 "question": "退货运费谁承担", "answer": "质量问题由商家承担"}]
CITATIONS_V2 = [{"n": 1, "chunk_id": 9, "section_path": "售后手册 > MH-HP12 恒温",
                 "question": "恒温多少度", "answer": "38℃"},
                {"n": 2, "chunk_id": 11, "section_path": "售后手册 > MH-HP12 清洁",
                 "question": "怎么清洁", "answer": "拆下滤芯冲洗"}]


def case_kwargs(eval_id: str = "A01", **over) -> dict:
    """upsert 参数样板;strategy 显式传 hybrid_rerank(与评估主程序调用方一致)。"""
    kw = dict(bucket="A_policy", query="退货邮费谁出", strategy="hybrid_rerank",
              answer="判编造的答案", reason="编在第二句", citations=CITATIONS_V1,
              judge_model="judge-x")
    kw.update(over)
    return dict(eval_id=eval_id, **kw)


async def _id_of(s, eval_id: str) -> int:
    return (await s.execute(
        sa.select(FaithCaseORM.id).where(FaithCaseORM.eval_id == eval_id))).scalar_one()


@pytest.fixture
async def clean_faith_cases(session_factory):
    """台账表隔离:每测试前清空(persistent DB 共享,同 conftest clean_knowledge_tables 惯例)。

    警告:faith_cases 是 T20 验收数据——跑过本文件即被清空(连人工处置记录一起),
    对演示库慎跑(同 tests/test_low_confidence_repo.py clean_lc_tables 的提醒)。
    """
    async with session_factory() as s:
        await s.execute(text("DELETE FROM faith_cases"))
        await s.commit()
    yield session_factory


@pytest.fixture
async def seen(clean_faith_cases):
    """预置一题 A01(首判一次);两个时间列都拨回 2020 当哨兵,供「刷没刷/改没改」断言。

    DATETIME 秒级精度,先建后判可能同秒(刷新前后相等),"比 now 更大"式断言会假绿;
    哨兵值让「已离开 2020」等价于「被写过」、「仍是 2020」等价于「没被动过」。
    A01 排序垫底也由此确定。
    """
    async with clean_faith_cases() as s:
        await FaithCasesRepo(s).upsert_case(**case_kwargs("A01"))
        await s.execute(text(
            "UPDATE faith_cases SET first_seen_at='2020-01-01 00:00:00', "
            "last_seen_at='2020-01-01 00:00:00' WHERE eval_id='A01'"))
        await s.commit()
    yield clean_faith_cases


@pytest.mark.integration
async def test_insert_new_case(seen):
    """首判:新行落库 seen_count=1/未解决,返回 (id, recurred=False)。"""
    async with seen() as s:
        cid, recurred = await FaithCasesRepo(s).upsert_case(**case_kwargs("A02"))
    async with seen() as s:
        rows = (await s.execute(
            sa.select(FaithCaseORM).order_by(FaithCaseORM.id.asc()))).scalars().all()
    new = rows[-1]
    assert (cid, recurred) == (new.id, False)
    assert (new.eval_id, new.status, new.seen_count) == ("A02", "未解决", 1)
    assert len(rows) == 2                     # A01 预置行之外只多这一行
    assert new.resolved_at is None and new.resolution is None


@pytest.mark.integration
async def test_citations_none_lands_sql_null(seen):
    """老数据没记证据快照 → citations 落 SQL NULL,WHERE citations IS NULL 查得到(不是 JSON 'null')。"""
    async with seen() as s:
        await FaithCasesRepo(s).upsert_case(**case_kwargs("A02", citations=None))
        null_rows = (await s.execute(
            sa.select(sa.func.count()).select_from(FaithCaseORM)
            .where(FaithCaseORM.citations.is_(None)))).scalar_one()
    assert null_rows == 1


@pytest.mark.integration
async def test_rejudge_updates_snapshot(seen):
    """再判:不新增行,快照(bucket/query/strategy/answer/reason/citations)全换最新、
    seen_count+1、last_seen_at 刷新,first_seen_at 不动。"""
    async with seen() as s:
        cid, recurred = await FaithCasesRepo(s).upsert_case(**case_kwargs(
            "A01", bucket="B_model", query="恒温多少度", strategy="dense",
            answer="重判答案", reason="理由也换了",
            citations=CITATIONS_V2, judge_model="judge-y"))
    async with seen() as s:
        rows = (await s.execute(sa.select(FaithCaseORM))).scalars().all()
    row = rows[0]
    assert len(rows) == 1                     # uk_eval_id 一题一行:再判不新增
    assert recurred is False                  # 未处置过的题不算复发
    assert (row.id, row.answer, row.reason, row.judge_model) == (
        cid, "重判答案", "理由也换了", "judge-y")
    assert (row.bucket, row.query, row.strategy) == ("B_model", "恒温多少度", "dense")   # 快照三列换新
    assert row.seen_count == 2
    assert row.citations == CITATIONS_V2      # citations JSON 快照换成最新
    assert row.last_seen_at > datetime(2020, 1, 2)   # 离开 2020 哨兵 → 被刷新
    assert row.first_seen_at == datetime(2020, 1, 1)  # 首次判出时间不随再判变(哨兵仍原样)


@pytest.mark.integration
async def test_recurrence_reopens(seen):
    """已解决的题再被判出 → 复发:退回未解决、resolution 清空、resolved_at 保留。"""
    async with seen() as s:
        repo = FaithCasesRepo(s)
        assert await repo.set_resolution(await _id_of(s, "A01"), "已解决", "补齐了 MH 手册对应节")
        _, recurred = await repo.upsert_case(**case_kwargs("A01", answer="复发版答案"))
    async with seen() as s:
        row = (await s.execute(
            sa.select(FaithCaseORM).where(FaithCaseORM.eval_id == "A01"))).scalar_one()
    assert recurred is True
    assert row.status == "未解决"
    assert row.resolution is None             # 旧处置说明清空:待处理列表里重新交代
    assert row.resolved_at is not None        # 复发标记:上一次处置时间仍留着
    assert (row.answer, row.seen_count) == ("复发版答案", 2)


@pytest.mark.integration
async def test_recurrence_reopens_wuyong(seen):
    """无需解决的题再被判出 → 同样退回未解决(resolution/resolved_at 同复发语义)。"""
    async with seen() as s:
        repo = FaithCasesRepo(s)
        assert await repo.set_resolution(await _id_of(s, "A01"), "无需解决", "手册里就是这么写的")
        _, recurred = await repo.upsert_case(**case_kwargs("A01", answer="复发版答案"))
    async with seen() as s:
        row = (await s.execute(
            sa.select(FaithCaseORM).where(FaithCaseORM.eval_id == "A01"))).scalar_one()
    assert recurred is True
    assert row.status == "未解决"
    assert row.resolution is None
    assert row.resolved_at is not None


@pytest.mark.integration
async def test_list_page_filter_and_total(seen):
    """status 页签过滤 + 总数;page/page_size 切片(排序 last_seen_at desc, id desc)。"""
    async with seen() as s:
        repo = FaithCasesRepo(s)
        await repo.upsert_case(**case_kwargs("A02"))
        await repo.upsert_case(**case_kwargs("A03", bucket="C_colloquial", query="能寄到国外吗"))
        assert await repo.set_resolution(await _id_of(s, "A02"), "已解决", "补齐了 MH 手册对应节")
    async with seen() as s:
        repo = FaithCasesRepo(s)
        page1, total = await repo.list_page(page=1, page_size=2)
        page2, _ = await repo.list_page(page=2, page_size=2)
        solved, solved_total = await repo.list_page(status="已解决")
        opened, open_total = await repo.list_page(status="未解决")
    assert total == 3 and [r.eval_id for r in page1] == ["A03", "A02"]
    assert [r.eval_id for r in page2] == ["A01"]     # 哨兵行 2020 垫底,落到第二页
    assert (solved_total, [r.eval_id for r in solved]) == (1, ["A02"])
    assert (open_total, [r.eval_id for r in opened]) == (2, ["A03", "A01"])


@pytest.mark.integration
async def test_set_resolution(seen):
    """标已解决:status/resolution/resolved_at 落;不存在的 id 返回 False(API 404 依据)。"""
    async with seen() as s:
        repo = FaithCasesRepo(s)
        ok = await repo.set_resolution(await _id_of(s, "A01"), "已解决", "补齐了 MH 手册对应节")
        missing = await repo.set_resolution(999_999_999, "已解决", "查无此案")
    async with seen() as s:
        row = (await s.execute(
            sa.select(FaithCaseORM).where(FaithCaseORM.eval_id == "A01"))).scalar_one()
    assert ok is True and missing is False
    assert row.status == "已解决"
    assert row.resolution == "补齐了 MH 手册对应节"
    assert row.resolved_at is not None


@pytest.mark.integration
async def test_stats(seen):
    """各状态计数 + 台账累计 seen 总数 + 行数(一题一行);页面 KPI 的唯一数据源。"""
    async with seen() as s:
        repo = FaithCasesRepo(s)
        await repo.upsert_case(**case_kwargs("A01"))     # A01 再判 → 未解决, seen_count=2
        await repo.upsert_case(**case_kwargs("A02"))     # 新判 → 未解决, seen_count=1
        await repo.upsert_case(**case_kwargs("A03"))     # 新判 → 处置为无需解决
        assert await repo.set_resolution(await _id_of(s, "A03"), "无需解决", "手册里就是这么写的")
    async with seen() as s:
        stats = await FaithCasesRepo(s).stats()
    assert set(stats) == {"未解决", "已解决", "无需解决", "total_cases", "total_seen"}
    assert [stats[k] for k in ("未解决", "已解决", "无需解决")] == [2, 0, 1]
    assert stats["total_cases"] == 3                  # 一题一行 = distinct eval_id
    assert stats["total_seen"] == 4                   # 1+2+1:重判累计进 seen
