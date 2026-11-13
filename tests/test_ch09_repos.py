# tests/test_ch09_repos.py
"""ch09 飞轮地基:review_queue / eval_runs 两表 + low_confidence_questions 两新列的仓储语义。"""
import pytest
import sqlalchemy as sa
from sqlalchemy import text

from app.db.models import EvalRunORM, LowConfidenceQuestionORM
from app.repositories.low_confidence import LowConfidenceRepo
from app.repositories.review_queue import EvalRunRepo, ReviewQueueRepo

SNAPSHOT = [
    {"n": 1, "chunk_id": 7, "section_path": "退货政策 > 退换货运费承担",
     "question": "退货运费谁承担", "answer": "质量问题由商家承担", "score": 0.91},
    {"n": 2, "chunk_id": 9, "section_path": "售后手册 > MH-HP12 恒温",
     "question": "恒温多少度", "answer": "38℃", "score": 0.55},
]


@pytest.fixture
async def clean_ch09_tables(session_factory):
    """ch09 三表隔离:每测试前按 FK 依赖顺序清空(topic_classifications → low_conf → review_queue → eval_runs)。

    警告:low_confidence_questions 同时是 ch04 入池表与 ch09 飞轮输入,跑过本文件即被清空,
    对演示库慎跑(同 tests/test_low_confidence_repo.py clean_lc_tables 的提醒)。
    """
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.execute(text("DELETE FROM review_queue"))
        await s.execute(text("DELETE FROM eval_runs"))
        await s.commit()
    yield session_factory


@pytest.mark.integration
async def test_insert_low_conf_with_snapshot(clean_ch09_tables):
    """落池快照原样进 JSON 列:审核页要展示的 Top 片段与分数一字不差。"""
    async with clean_ch09_tables() as s:
        rid = await LowConfidenceRepo(s).insert(
            conversation_id=None, raw_question="恒温多少度", source="retrieval_low_conf",
            reason="零召回", original_question="这个恒温多少度呀", retrieved_chunks=SNAPSHOT)
        row = (await s.execute(
            sa.select(LowConfidenceQuestionORM)
            .where(LowConfidenceQuestionORM.id == rid))).scalar_one()
    assert row.retrieved_chunks[0]["score"] == 0.91
    assert row.retrieved_chunks == SNAPSHOT
    assert row.original_question == "这个恒温多少度呀"


@pytest.mark.integration
async def test_insert_low_conf_without_snapshot(clean_ch09_tables):
    """没走检索的入口不传快照 → 落 SQL NULL(不是 JSON 'null'),IS NULL 查得到。"""
    async with clean_ch09_tables() as s:
        rid = await LowConfidenceRepo(s).insert(
            conversation_id=None, raw_question="量子猫砂盆怎么退",
            source="self_check", reason="证据不足自评拒答")
        row = (await s.execute(
            sa.select(LowConfidenceQuestionORM)
            .where(LowConfidenceQuestionORM.id == rid))).scalar_one()
        null_count = (await s.execute(
            sa.select(sa.func.count()).select_from(LowConfidenceQuestionORM)
            .where(LowConfidenceQuestionORM.retrieved_chunks.is_(None)))).scalar_one()
    assert row.retrieved_chunks is None
    assert row.matched_review_id is None
    assert null_count == 1


@pytest.mark.integration
async def test_review_create_increment_and_approve(clean_ch09_tables):
    """新建 count=1,查重命中累加到 3;approve 仅「待审」生效,二次 approve 返回 False 且不改答案。"""
    async with clean_ch09_tables() as s:
        repo = ReviewQueueRepo(s)
        rid = await repo.create(normalized_question="猫砂盆怎么退", ai_suggested_answer="按售后退")
        await repo.increment(rid)
        await repo.increment(rid)
    async with clean_ch09_tables() as s:
        assert (await ReviewQueueRepo(s).get(rid)).occurrence_count == 3
    async with clean_ch09_tables() as s:
        assert await ReviewQueueRepo(s).approve(rid, "签收后 7 天内可退") is True
    async with clean_ch09_tables() as s:
        repo = ReviewQueueRepo(s)
        assert await repo.approve(rid, "重复审批") is False
        row = await repo.get(rid)
    assert (row.review_status, row.approved_answer) == ("通过", "签收后 7 天内可退")


@pytest.mark.integration
async def test_pending_candidates_include_all_statuses(clean_ch09_tables):
    """查重候选 = 队列全部状态(驳回即终审也参与比对),updated_at 降序取最新。"""
    async with clean_ch09_tables() as s:
        repo = ReviewQueueRepo(s)
        keep = await repo.create(normalized_question="待审问题", ai_suggested_answer=None)
        rejected = await repo.create(normalized_question="驳回问题", ai_suggested_answer=None)
        approved = await repo.create(normalized_question="通过问题", ai_suggested_answer=None)
        assert await repo.reject(rejected) is True
        assert await repo.approve(approved, "已补的答案") is True
        # DATETIME 秒级精度:显式哨兵拉出 updated_at 差,避免同秒并列让排序断言假绿
        for rid, ts in ((keep, "2020-01-01 00:00:00"), (approved, "2020-01-02 00:00:00"),
                        (rejected, "2020-01-03 00:00:00")):
            await s.execute(text("UPDATE review_queue SET updated_at=:ts WHERE id=:id"),
                            {"ts": ts, "id": rid})
        await s.commit()
    async with clean_ch09_tables() as s:
        rows = await ReviewQueueRepo(s).pending_candidates(limit=50)
    assert [r.id for r in rows] == [rejected, approved, keep]
    assert {r.review_status for r in rows} == {"待审", "通过", "驳回"}


@pytest.mark.integration
async def test_list_queue_orders_by_occurrence(clean_ch09_tables):
    """列表按 occurrence_count 降序、id 降序;status 过滤后总数同口径;分页切片正确。"""
    async with clean_ch09_tables() as s:
        repo = ReviewQueueRepo(s)
        low = await repo.create(normalized_question="低频问题", ai_suggested_answer=None)
        high = await repo.create(normalized_question="高频问题", ai_suggested_answer=None)
        mid = await repo.create(normalized_question="中频问题", ai_suggested_answer=None)
        for _ in range(4):
            await repo.increment(high)      # 5 次
        for _ in range(2):
            await repo.increment(mid)       # 3 次
        assert await repo.reject(mid) is True
    async with clean_ch09_tables() as s:
        repo = ReviewQueueRepo(s)
        rows, total = await repo.list(page=1, page_size=10)
        page2, _ = await repo.list(page=2, page_size=2)
        pending, pending_total = await repo.list(status="待审")
    assert total == 3
    assert [r.id for r in rows] == [high, mid, low]
    assert [r.id for r in page2] == [low]
    assert (pending_total, [r.id for r in pending]) == (2, [high, low])


@pytest.mark.integration
async def test_set_matched_links_and_leaves_unmatched(clean_ch09_tables):
    """归并回写 matched_review_id:该行退出 list_unmatched,可按键反查;不存在的 id 返回 None。"""
    async with clean_ch09_tables() as s:
        lc = LowConfidenceRepo(s)
        first = await lc.insert(conversation_id=None, raw_question="猫砂盆怎么退",
                               source="self_check", reason="r")
        second = await lc.insert(conversation_id=None, raw_question="猫砂盆能退吗",
                                source="self_check", reason="r")
        review = await ReviewQueueRepo(s).create(normalized_question="猫砂盆怎么退",
                                                 ai_suggested_answer=None)
        await lc.set_matched(first, review)
    async with clean_ch09_tables() as s:
        repo = LowConfidenceRepo(s)
        unmatched = await repo.list_unmatched()
        by_review = await repo.list_by_review(review)
        row = await repo.get(first)
        missing = await repo.get(999_999_999)
    assert [r.id for r in unmatched] == [second]
    assert [r.id for r in by_review] == [first]
    assert row.matched_review_id == review
    assert missing is None


@pytest.mark.integration
async def test_eval_runs_roundtrip(clean_ch09_tables):
    """评估轮次落表:最新在前(created_at/id 降序),metrics JSON 原样读回。"""
    m1 = {"recall_at_k": 0.82, "mrr": 0.71, "faithfulness": 0.90}
    m2 = {"recall_at_k": 0.80, "mrr": 0.69, "faithfulness": 0.88}
    async with clean_ch09_tables() as s:
        repo = EvalRunRepo(s)
        r1 = await repo.insert(triggered_by="定时", dataset_size=12, metrics=m1)
        r2 = await repo.insert(triggered_by="手动", dataset_size=12, metrics=m2)
    async with clean_ch09_tables() as s:
        repo = EvalRunRepo(s)
        rows = await repo.list_recent()
        newest = await repo.list_recent(limit=1)
    assert [r.id for r in rows] == [r2, r1]
    assert [r.id for r in newest] == [r2]
    assert rows[0].metrics == m2
    assert rows[1].metrics == m1
    assert (rows[0].triggered_by, rows[1].triggered_by) == ("手动", "定时")
    assert rows[0].dataset_size == 12 and isinstance(rows[0], EvalRunORM)
