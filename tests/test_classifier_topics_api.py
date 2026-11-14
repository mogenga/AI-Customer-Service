# tests/test_classifier_topics_api.py
"""主题分布 API():17 类问题量 + 样例,空表全零。

路由级测试:直挂 create_topics_router + ASGITransport 同事件循环(同 test_review_api 惯例)。
警告:本文件会清空 topic_classifications / low_confidence_questions / review_queue(演示池),
对演示库慎跑(同 test_classifier_topics_repo 的提醒)。
"""
import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text

from app.api.routes_topics import create_topics_router
from app.core.taxonomy import TOPIC_NAMES
from app.repositories.low_confidence import LowConfidenceRepo
from app.repositories.review_queue import ReviewQueueRepo
from app.repositories.topic_classifications import TopicClassificationsRepo

pytestmark = pytest.mark.integration


@pytest.fixture
async def clean(session_factory):
    """三表隔离:按 FK 依赖顺序清空(topic_classifications → low_conf → review_queue)。"""
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.execute(text("DELETE FROM review_queue"))
        await s.commit()
    yield session_factory


def _client(factory):
    app = FastAPI()
    app.include_router(create_topics_router(factory))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_distribution_empty(clean):
    """空表:total=0、latest=None,17 项按 TOPIC_NAMES 顺序全零、无样例。"""
    async with _client(clean) as c:
        d = (await c.get("/api/topics/distribution")).json()
    assert d["total"] == 0 and d["latest_classified_at"] is None
    assert [x["name"] for x in d["classes"]] == list(TOPIC_NAMES)
    assert all(x["count"] == 0 and x["samples"] == [] for x in d["classes"])


async def test_distribution_counts_and_dedupes_samples(clean):
    """多标签行每个命中类各计一次;同类同文本计两次但样例只列一次;最近归类时间非空。"""
    async with clean() as s:
        lc = LowConfidenceRepo(s)
        rq = ReviewQueueRepo(s)
        tc = TopicClassificationsRepo(s)
        rid = await rq.create(normalized_question="买大了想退", ai_suggested_answer=None)
        q1 = await lc.insert(conversation_id=None, raw_question="x", source="self_check", reason="x")
        q2 = await lc.insert(conversation_id=None, raw_question="y", source="self_check", reason="x")
        q3 = await lc.insert(conversation_id=None, raw_question="有货吗", source="self_check", reason="x")
        await lc.set_matched(q1, rid)
        await lc.set_matched(q2, rid)
        await tc.insert_many([{"question_id": q1, "labels": ["尺码", "退换货"]},
                              {"question_id": q2, "labels": ["尺码"]},
                              {"question_id": q3, "labels": ["库存补货"]}])
    async with _client(clean) as c:
        d = (await c.get("/api/topics/distribution")).json()
    by = {x["name"]: x for x in d["classes"]}
    assert d["total"] == 3
    assert by["尺码"]["count"] == 2 and by["尺码"]["samples"] == ["买大了想退"]  # 同文本去重
    assert by["退换货"]["count"] == 1
    assert by["库存补货"]["samples"] == ["有货吗"]
    assert d["latest_classified_at"] is not None
