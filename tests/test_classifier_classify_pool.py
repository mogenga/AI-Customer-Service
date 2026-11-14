# tests/test_classifier_classify_pool.py
"""旁路批量归类:条数校验、凑批闸、单事务写库与重跑幂等、服务异常零写入、空文本跳过。"""
import json

import pytest
from sqlalchemy import text

from app.repositories.low_confidence import LowConfidenceRepo
from app.repositories.topic_classifications import TopicClassificationsRepo
from scripts.classifier.classify_pool import classify_batch, run


class FakeClient:
    def __init__(self, results):
        self.results, self.calls = results, []

    async def post(self, url, json):
        self.calls.append(json)

        class R:
            def raise_for_status(self):
                pass

            def json(self_inner):
                return {"results": self.results}

        return R()


class DownClient:
    async def post(self, url, json):
        raise RuntimeError("connect refused")


async def test_classify_batch_rejects_count_mismatch():
    with pytest.raises(ValueError):
        await classify_batch(FakeClient([{"labels": ["物流"]}]), "http://x", ["a", "b"])


@pytest.fixture
async def clean_classifier_tables(session_factory):
    """三表隔离:每测试前按 FK 依赖顺序清空(topic_classifications → low_conf → review_queue)。

    警告:low_confidence_questions / review_queue 是飞轮与演示数据,跑过本文件即被清空
    (同 tests/test_classifier_topics_repo.py clean_classifier_tables 的提醒)。
    """
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.execute(text("DELETE FROM review_queue"))
        await s.commit()
    yield session_factory


async def _seed(factory, raw: str) -> int:
    async with factory() as s:
        return await LowConfidenceRepo(s).insert(
            conversation_id=None, raw_question=raw, source="self_check", reason="x")


@pytest.mark.integration
async def test_run_below_batch_without_force(clean_classifier_tables, tmp_path):
    """不足 min_batch 且无 --force:不调服务、不写库,报告仍落盘(status=below_batch)。"""
    await _seed(clean_classifier_tables, "有货吗")
    client = FakeClient([])      # 若真的发请求,1 条文本配 0 条结果会立刻 ValueError
    out = await run(clean_classifier_tables, min_batch=10, client=client, report_dir=tmp_path)
    assert out["status"] == "below_batch" and out["written"] == 0
    assert client.calls == []
    report = json.loads((tmp_path / "classify_run.json").read_text(encoding="utf-8"))
    assert report == out


@pytest.mark.integration
async def test_run_writes_and_is_idempotent(clean_classifier_tables, tmp_path):
    """首跑写 2 行并计数;二跑已归类行不再捞 → empty、零写入、不再调服务、不产生重复行。"""
    await _seed(clean_classifier_tables, "有货吗")
    await _seed(clean_classifier_tables, "买大了想退")
    client = FakeClient([{"labels": ["库存补货"]}, {"labels": ["尺码", "退换货"]}])
    out1 = await run(clean_classifier_tables, min_batch=1, client=client, report_dir=tmp_path)
    out2 = await run(clean_classifier_tables, min_batch=1, client=client, report_dir=tmp_path)
    assert out1["status"] == "done" and out1["written"] == 2 and out1["pending"] == 2
    assert out1["counts"] == {"库存补货": 1, "尺码": 1, "退换货": 1}
    assert out2["status"] == "empty" and out2["written"] == 0 and out2["pending"] == 0
    assert len(client.calls) == 1                  # 第二遍不调服务
    async with clean_classifier_tables() as s:
        assert await TopicClassificationsRepo(s).count() == 2
    assert json.loads((tmp_path / "classify_run.json").read_text(encoding="utf-8")) == out2


@pytest.mark.integration
async def test_run_skips_blank_text_rows(clean_classifier_tables, tmp_path):
    """全空白行不进批次、记 skipped,不把空文本喂模型(Review Focus 5)。

    钉两层口径:严格空串 "" 由仓储 SQL(`text != ''`)就地排除,根本不进 pending;
    能漏到脚本层的只有空白串(如 "   "),脚本再兜一层 strip → skipped,不发送。
    """
    await _seed(clean_classifier_tables, "   ")
    await _seed(clean_classifier_tables, "")
    await _seed(clean_classifier_tables, "买大了想退")
    client = FakeClient([{"labels": ["尺码", "退换货"]}])
    out = await run(clean_classifier_tables, min_batch=1, client=client, report_dir=tmp_path)
    assert out["skipped"] == 1 and out["written"] == 1 and out["pending"] == 2
    assert client.calls == [{"texts": ["买大了想退"]}]


@pytest.mark.integration
async def test_run_propagates_service_error_and_writes_nothing(clean_classifier_tables, tmp_path):
    """推理服务不在线:异常上抛、零写入、不留半批、不落报告(Review Focus 1)。"""
    await _seed(clean_classifier_tables, "有货吗")
    with pytest.raises(RuntimeError):
        await run(clean_classifier_tables, min_batch=1, client=DownClient(), report_dir=tmp_path)
    assert not (tmp_path / "classify_run.json").exists()
    async with clean_classifier_tables() as s:
        assert await TopicClassificationsRepo(s).count() == 0


@pytest.mark.integration
async def test_run_count_mismatch_writes_nothing(clean_classifier_tables, tmp_path):
    """服务返回条数与请求不等:run 抛 ValueError、零写入、不落报告,绝不写错位标签(Review Focus 2)。"""
    await _seed(clean_classifier_tables, "有货吗")
    await _seed(clean_classifier_tables, "买大了想退")
    with pytest.raises(ValueError):
        await run(clean_classifier_tables, min_batch=1,
                  client=FakeClient([{"labels": ["库存补货"]}]), report_dir=tmp_path)
    assert not (tmp_path / "classify_run.json").exists()
    async with clean_classifier_tables() as s:
        assert await TopicClassificationsRepo(s).count() == 0
