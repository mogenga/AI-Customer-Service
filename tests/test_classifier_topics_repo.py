# tests/test_classifier_topics_repo.py
"""归类结果表 topic_classifications 的仓储语义:批量写去重、三级文本回退、已归类排除。"""
import pytest
import sqlalchemy as sa
from sqlalchemy import text

from app.db.models import LowConfidenceQuestionORM, TopicClassificationORM
from app.repositories.low_confidence import LowConfidenceRepo
from app.repositories.review_queue import ReviewQueueRepo
from app.repositories.topic_classifications import TopicClassificationsRepo

pytestmark = pytest.mark.integration

@pytest.fixture
async def clean_classifier_tables(session_factory):
    """三表隔离:每测试前按 FK 依赖顺序清空(topic_classifications → low_conf → review_queue)。

    警告:low_confidence_questions / review_queue 是飞轮与演示数据,跑过本文件即被清空,
    对演示库慎跑(同 tests/test_ch09_repos.py clean_ch09_tables 的提醒)。
    """
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.execute(text("DELETE FROM review_queue"))
        await s.commit()
    yield session_factory

async def _seed(factory, raw="原话", original=None):
    async with factory() as s:
        return await LowConfidenceRepo(s).insert(
            conversation_id=None, raw_question=raw, source="self_check",
            reason="证据不足", original_question=original)

async def test_insert_many_and_count(clean_classifier_tables):
    q1 = await _seed(clean_classifier_tables)
    q2 = await _seed(clean_classifier_tables)
    async with clean_classifier_tables() as s:
        repo = TopicClassificationsRepo(s)
        assert await repo.insert_many([
            {"question_id": q1, "labels": ["尺码", "退换货"]},
            {"question_id": q2, "labels": ["物流"]},
        ]) == 2
        assert await repo.count() == 2
        assert await repo.latest_classified_at() is not None

async def test_insert_many_skips_existing(clean_classifier_tables):
    q1 = await _seed(clean_classifier_tables)
    async with clean_classifier_tables() as s:
        repo = TopicClassificationsRepo(s)
        assert await repo.insert_many([{"question_id": q1, "labels": ["物流"]}]) == 1
        assert await repo.insert_many([{"question_id": q1, "labels": ["支付"]}]) == 0
        row = (await s.execute(sa.select(TopicClassificationORM))).scalar_one()
    assert row.labels == ["物流"]      # 不覆盖已归类结果

async def test_list_unclassified_uses_three_level_fallback(clean_classifier_tables):
    q_raw = await _seed(clean_classifier_tables, raw="检索问法")
    q_original = await _seed(clean_classifier_tables, raw="检索问法2", original="用户原话")
    async with clean_classifier_tables() as s:
        rid = await ReviewQueueRepo(s).create(normalized_question="标准化问法",
                                              ai_suggested_answer=None)
        await LowConfidenceRepo(s).set_matched(q_original, rid)
    async with clean_classifier_tables() as s:
        rows = await TopicClassificationsRepo(s).list_unclassified(limit=10)
    texts = {r["question_id"]: r["text"] for r in rows}
    assert texts[q_raw] == "检索问法"
    assert texts[q_original] == "标准化问法"

async def test_list_unclassified_excludes_classified(clean_classifier_tables):
    q1 = await _seed(clean_classifier_tables)
    q2 = await _seed(clean_classifier_tables)
    async with clean_classifier_tables() as s:
        await TopicClassificationsRepo(s).insert_many([{"question_id": q1, "labels": ["物流"]}])
    async with clean_classifier_tables() as s:
        rows = await TopicClassificationsRepo(s).list_unclassified(limit=10)
    assert [r["question_id"] for r in rows] == [q2]

async def test_list_all_with_text_returns_labels_and_text(clean_classifier_tables):
    q1 = await _seed(clean_classifier_tables, raw="检索问法", original="买大了想退")
    async with clean_classifier_tables() as s:
        await TopicClassificationsRepo(s).insert_many(
            [{"question_id": q1, "labels": ["尺码", "退换货"]}])
    async with clean_classifier_tables() as s:
        rows = await TopicClassificationsRepo(s).list_all_with_text()
    assert rows[0]["labels"] == ["尺码", "退换货"]
    assert rows[0]["text"] == "买大了想退"
