# tests/test_flywheel.py
"""飞轮处理器(标准化 → 查重 → 入队)与两条原子写仓储方法的语义。

单测全用假仓储/假模型,不碰真库;create_and_link / increment_and_link 另用
integration 用例对真库验证「两步写一次提交」的落点。
"""
import asyncio
import json
import logging
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sqlalchemy import text

import app.services.flywheel as flywheel_mod
from app.core.config import Settings
from app.prompts.flywheel import DEDUP_SYSTEM_PROMPT, NORMALIZE_SYSTEM_PROMPT
from app.repositories.low_confidence import LowConfidenceRepo
from app.repositories.review_queue import ReviewQueueRepo
from app.services.flywheel import FlywheelProcessor, dedup_question, normalize_question


def _settings(**over) -> Settings:
    kw = {
        "_env_file": None,   # 单测封闭:不读仓库 .env
        "llm_base_url": "https://api.test/v1",
        "llm_api_key": "sk-test",
        "llm_model": "test-model",
        "llm_temperature": 0.7,
    }
    kw.update(over)
    return Settings(**kw)


class QueueLLM:
    """按序返回预设文本;元素是 Exception 时抛出。只剩最后一条时常量复用(毒丸测试用)。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.seen = []

    async def ainvoke(self, messages):
        self.calls += 1
        self.seen.append(list(messages))
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        return AIMessage(content=item)


def _normalize_json(question="猫砂盆怎么退货", answer="以平台规则为准") -> str:
    return json.dumps({"normalized_question": question, "example_answer": answer},
                      ensure_ascii=False)


def _dedup_json(duplicate_id) -> str:
    return json.dumps({"duplicate_id": duplicate_id, "reason": "同义问法"},
                      ensure_ascii=False)


def _low_conf_row(row_id=1, raw="这个猫砂盆咋退呀", original=None):
    return SimpleNamespace(id=row_id, raw_question=raw, original_question=original,
                           matched_review_id=None)


def _review_row(review_id, question="猫砂盆怎么退货", status="待审", count=1):
    return SimpleNamespace(id=review_id, normalized_question=question,
                           review_status=status, occurrence_count=count)


class FakeSession:
    def __init__(self, factory):
        self.factory = factory

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeSessionFactory:
    """callable → 异步上下文管理器;记录开过几次会话(原子方法必须只开一个)。"""

    def __init__(self):
        self.sessions = 0

    def __call__(self):
        self.sessions += 1
        return FakeSession(self)


class FakeLowConfStore:
    """真行为的内存版 low-conf 表:list_unmatched 按 id 升序、set_matched 回写。"""

    def __init__(self, rows):
        self.rows = {r.id: r for r in rows}

    def unmatched(self):
        return [self.rows[k] for k in sorted(self.rows) if self.rows[k].matched_review_id is None]


class ReviewStore:
    def __init__(self, rows=()):
        self.rows = {r.id: r for r in rows}
        self._next = max(self.rows, default=0) + 1

    def pending(self, limit=50):
        return [self.rows[k] for k in sorted(self.rows, reverse=True)][:limit]

    def create(self, question, answer):
        rid = self._next
        self._next += 1
        self.rows[rid] = SimpleNamespace(id=rid, normalized_question=question,
                                         ai_suggested_answer=answer,
                                         review_status="待审", occurrence_count=1)
        return rid

    def increment(self, rid):
        self.rows[rid].occurrence_count += 1


def _patch_repos(monkeypatch, low_store, review_store):
    """把两个仓储替换成由内存 dict 支撑的假实现(接口与真 repo 一致)。

    条件链接语义同真仓储:低置信行已归并(matched_review_id 非 NULL)时不动计数、
    create_and_link 删掉刚建的行并返回 None——「谁先置位谁赢」。
    """

    class FakeLowConfRepo:
        def __init__(self, session):
            self.session = session

        async def list_unmatched(self, limit=50):
            return low_store.unmatched()[:limit]

        async def set_matched(self, row_id, review_id):
            low_store.rows[row_id].matched_review_id = review_id

        async def get(self, row_id):
            return low_store.rows.get(row_id)

    class FakeReviewQueueRepo:
        def __init__(self, session):
            self.session = session

        async def pending_candidates(self, limit=50):
            return review_store.pending(limit)

        async def create_and_link(self, *, low_conf_id, normalized_question,
                                  ai_suggested_answer):
            rid = review_store.create(normalized_question, ai_suggested_answer)
            row = low_store.rows[low_conf_id]
            if row.matched_review_id is not None:      # 丢竞态:撤掉刚建的行
                del review_store.rows[rid]
                return None
            row.matched_review_id = rid
            return rid

        async def increment_and_link(self, *, low_conf_id, review_id):
            if low_store.rows[low_conf_id].matched_review_id is not None:
                return False                           # 条件 UPDATE 命中 0 行
            review_store.increment(review_id)
            low_store.rows[low_conf_id].matched_review_id = review_id
            return True

        async def get(self, review_id):
            return review_store.rows.get(review_id)

    monkeypatch.setattr(flywheel_mod, "LowConfidenceRepo", FakeLowConfRepo)
    monkeypatch.setattr(flywheel_mod, "ReviewQueueRepo", FakeReviewQueueRepo)


def _processor(responses, low_store, review_store, monkeypatch, settings=None):
    factory = FakeSessionFactory()
    proc = FlywheelProcessor(factory, QueueLLM(responses), settings or _settings())
    _patch_repos(monkeypatch, low_store, review_store)
    return proc, factory


# ── 纯函数接线:标准问题 ≤200 字约束与查重解析 ────────────────────────


async def test_normalize_question_prompt_wiring_and_trim():
    """系统 prompt 在首、原话在次;输出 trim;示例答案非字符串 → None。"""
    llm = QueueLLM([json.dumps({"normalized_question": "  猫砂盆怎么退货 ",
                                "example_answer": {"bad": 1}}, ensure_ascii=False)])
    normalized, answer = await normalize_question(llm, "这个猫砂盆咋退呀")
    assert (normalized, answer) == ("猫砂盆怎么退货", None)
    assert llm.calls == 1
    assert isinstance(llm.seen[0][0], SystemMessage)
    assert llm.seen[0][0].content == NORMALIZE_SYSTEM_PROMPT
    assert isinstance(llm.seen[0][1], HumanMessage)
    assert llm.seen[0][1].content == "这个猫砂盆咋退呀"


async def test_normalize_question_retries_once_then_falls_back():
    """连续两次坏 JSON → (原话截断 512, None),共两次外呼。"""
    raw = "猫砂盆咋退" * 200
    llm = QueueLLM(["不是 JSON", "还不是 JSON"])
    assert await normalize_question(llm, raw) == (raw[:512], None)
    assert llm.calls == 2


async def test_normalize_question_accepts_json_in_fence():
    llm = QueueLLM(["```json\n" + _normalize_json() + "\n```"])
    assert await normalize_question(llm, "q") == ("猫砂盆怎么退货", "以平台规则为准")


async def test_dedup_question_returns_claimed_id():
    """命中返回候选 id;越界 id 原样返回,由处理器按幻觉裁决(不在这里吞成 None)。"""
    candidates = [{"id": 5, "normalized_question": "猫砂盆怎么退货"}]
    hit = QueueLLM([_dedup_json(5)])
    miss = QueueLLM([_dedup_json(None)])
    assert await dedup_question(hit, "猫砂盆如何退货", candidates) == 5
    assert await dedup_question(miss, "猫砂盆如何退货", candidates) is None
    # 候选列表渲染进 Human 侧,模型看得到 id 与标准问题
    human = hit.seen[0][1].content
    assert "5" in human and "猫砂盆怎么退货" in human
    assert hit.seen[0][0].content == DEDUP_SYSTEM_PROMPT
    assert await dedup_question(QueueLLM([_dedup_json(99)]), "q", candidates) == 99


async def test_dedup_question_bad_json_raises_after_one_retry():
    """查重输出不可解析重试一次,仍坏 → 抛 ValueError(处理器据此留 NULL,不新建重复缺口)。"""
    llm = QueueLLM(["不是 JSON", "还不是 JSON"])
    with pytest.raises(ValueError):
        await dedup_question(llm, "q", [{"id": 1, "normalized_question": "q"}])
    assert llm.calls == 2


async def test_dedup_question_non_integer_id_raises():
    llm = QueueLLM([json.dumps({"duplicate_id": "5"}, ensure_ascii=False)] * 2)
    with pytest.raises(ValueError):
        await dedup_question(llm, "q", [{"id": 5, "normalized_question": "q"}])


async def test_dedup_question_missing_key_raises_not_none():
    """缺 duplicate_id 键 = 坏输出,不是「无重复」;重试后仍缺 → ValueError(不得当 None 新建)。"""
    llm = QueueLLM([json.dumps({"reason": "看起来像重复"}, ensure_ascii=False)] * 2)
    with pytest.raises(ValueError):
        await dedup_question(llm, "q", [{"id": 5, "normalized_question": "q"}])
    assert llm.calls == 2


# ── 处理器七例 ────────────────────────────────────────────────────────


async def test_process_one_creates_new_queue_row(monkeypatch):
    """未命中:新建「待审」行,出现次数 1、示例答案来自标准化,matched_review_id 回写新行 id。"""
    low = FakeLowConfStore([_low_conf_row(1, raw="这个猫砂盆咋退呀")])
    reviews = ReviewStore()
    proc, _ = _processor([_normalize_json(), _dedup_json(None)], low, reviews, monkeypatch)

    assert await proc.process_one(1) is True
    assert low.rows[1].matched_review_id == 1
    row = reviews.rows[1]
    assert (row.normalized_question, row.ai_suggested_answer) == ("猫砂盆怎么退货", "以平台规则为准")
    assert (row.review_status, row.occurrence_count) == ("待审", 1)


async def test_process_one_merges_into_rejected_row(monkeypatch):
    """命中「驳回」行:计数 +1、状态不变(驳回即终审不复活)、不新建第二行。"""
    low = FakeLowConfStore([_low_conf_row(7)])
    reviews = ReviewStore([_review_row(42, status="驳回", count=2)])
    proc, _ = _processor([_normalize_json(), _dedup_json(42)], low, reviews, monkeypatch)

    assert await proc.process_one(7) is True
    assert low.rows[7].matched_review_id == 42
    assert list(reviews.rows) == [42]                      # 没新建
    assert reviews.rows[42].review_status == "驳回"        # 状态不动
    assert reviews.rows[42].occurrence_count == 3


async def test_hallucinated_duplicate_id_skips_and_leaves_null(monkeypatch, caplog):
    """duplicate_id 不在候选集 → False、WARN、matched 留 NULL、绝不新建行。"""
    low = FakeLowConfStore([_low_conf_row(3)])
    reviews = ReviewStore([_review_row(5)])
    proc, _ = _processor([_normalize_json(), _dedup_json(99)], low, reviews, monkeypatch)

    with caplog.at_level(logging.WARNING, logger="app.services.flywheel"):
        assert await proc.process_one(3) is False
    assert low.rows[3].matched_review_id is None
    assert list(reviews.rows) == [5]
    assert "99" in caplog.text


async def test_normalize_fallback_on_bad_json(monkeypatch, caplog):
    """两次坏 JSON → 标准问题 = 原话截断 512 字、示例答案 None,仍入队。"""
    raw = "这个猫砂盆咋退呀" * 100          # 700 字 > 512 列宽
    low = FakeLowConfStore([_low_conf_row(4, raw=raw)])
    reviews = ReviewStore()
    proc, _ = _processor([], low, reviews, monkeypatch)
    llm = QueueLLM(["模型抽风没 JSON", "还是没 JSON"])
    proc._llm = llm

    with caplog.at_level(logging.WARNING, logger="app.services.flywheel"):
        assert await proc.process_one(4) is True
    assert llm.calls == 2                  # 只重试一次
    row = reviews.rows[1]
    assert row.normalized_question == raw[:512]
    assert row.normalized_question != raw
    assert row.ai_suggested_answer is None
    assert "normalize_fallback" in caplog.text


async def test_candidates_empty_skips_dedup_call(monkeypatch):
    """候选空 → 不调查重 LLM(只有一次标准化外呼),直接新建。"""
    low = FakeLowConfStore([_low_conf_row(1)])
    reviews = ReviewStore()
    proc, _ = _processor([], low, reviews, monkeypatch)
    llm = QueueLLM([_normalize_json()])
    proc._llm = llm

    assert await proc.process_one(1) is True
    assert llm.calls == 1
    assert low.rows[1].matched_review_id == 1


async def test_on_new_schedules_single_task(monkeypatch):
    """on_new 起后台任务;等任务落地后恰好处理一次(空候选 → 只有一次标准化外呼)。"""
    low = FakeLowConfStore([_low_conf_row(1)])
    reviews = ReviewStore()
    proc, _ = _processor([], low, reviews, monkeypatch)
    proc._llm = QueueLLM([_normalize_json()])

    proc.on_new(1)
    await asyncio.sleep(0)
    assert len(proc._tasks) == 1           # 单飞:只起一个任务
    for task in list(proc._tasks):
        await task
    assert low.rows[1].matched_review_id == 1
    assert proc._llm.calls == 1            # 只处理了一次


def test_on_new_without_running_loop_is_noop():
    """同步上下文(无运行中事件循环)调 on_new → no-op,不抛。"""
    proc = FlywheelProcessor(FakeSessionFactory(), QueueLLM([]), _settings())
    proc.on_new(1)                         # 无 loop:不得抛 RuntimeError
    assert proc._tasks == set()


async def test_on_new_while_locked_defers_then_drains(monkeypatch, caplog):
    """锁被占时 on_new 不丢触发:记入延后集合,持锁者收尾时补做,行最终归并。"""
    low = FakeLowConfStore([_low_conf_row(1), _low_conf_row(2)])
    reviews = ReviewStore()
    proc, _ = _processor([], low, reviews, monkeypatch)
    # row 1 空候选(1 次标准化)→ 新建;row 2 时已有候选(1 次标准化 + 1 次查重,判无重复)
    proc._llm = QueueLLM([_normalize_json(), _normalize_json(), _dedup_json(None)])

    async with proc._lock:                      # 模拟另一条正在处理
        with caplog.at_level(logging.WARNING, logger="app.services.flywheel"):
            proc.on_new(2)                      # 锁被占 → 延后
        assert proc._deferred == {2}
        assert not proc._tasks                  # 没起任务
        assert low.rows[2].matched_review_id is None
    assert "延后" in caplog.text

    assert await proc.process_one(1) is True    # 收尾时补做延后行
    assert low.rows[1].matched_review_id is not None
    assert low.rows[2].matched_review_id is not None
    assert proc._deferred == set()


async def test_on_new_while_locked_drain_goes_through_attempts(monkeypatch):
    """延后行补做失败同样计入 attempts,连续 3 次后不再重试(与 process_pending 同口径)。"""
    low = FakeLowConfStore([_low_conf_row(2)])
    reviews = ReviewStore()
    proc, _ = _processor([], low, reviews, monkeypatch)

    async def boom(llm, raw_question):
        raise RuntimeError("upstream down")

    monkeypatch.setattr(flywheel_mod, "normalize_question", boom)
    for _ in range(3):
        proc._deferred.add(2)
        await proc._drain_deferred()
    assert proc.attempts[2] == 3 and proc._deferred == set()
    assert low.rows[2].matched_review_id is None


async def test_process_one_is_idempotent_on_already_linked_row(monkeypatch):
    """同一行被 on_new 与 process_pending 先后捞到时,后到者不再累加/新建(已归并 → 跳过)。"""
    low = FakeLowConfStore([_low_conf_row(1)])
    reviews = ReviewStore([_review_row(42, count=1)])
    proc, _ = _processor([], low, reviews, monkeypatch)
    llm = QueueLLM([_normalize_json(), _dedup_json(42)])
    proc._llm = llm

    assert await proc.process_one(1) is True
    assert reviews.rows[42].occurrence_count == 2
    assert await proc.process_one(1) is True   # 已归并:返回 True 但不再动计数
    assert reviews.rows[42].occurrence_count == 2
    assert llm.calls == 2                      # 第二次没有外呼


async def test_link_lost_race_counts_as_skipped_without_double_write(monkeypatch):
    """查重命中回写时丢竞态(条件 UPDATE 0 行)→ 只计 skipped,不重复累加计数。"""
    low = FakeLowConfStore([_low_conf_row(1)])
    reviews = ReviewStore([_review_row(42, count=1)])
    proc, _ = _processor([], low, reviews, monkeypatch)
    proc._llm = QueueLLM([_normalize_json(), _dedup_json(42)])
    base_repo = flywheel_mod.ReviewQueueRepo

    class RacingRepo(base_repo):
        async def pending_candidates(self, limit=50):
            candidates = await super().pending_candidates(limit)
            low.rows[1].matched_review_id = 42   # 本行已读出(NULL),回写前被 on_new 抢先
            return candidates

    monkeypatch.setattr(flywheel_mod, "ReviewQueueRepo", RacingRepo)

    stats = await proc.process_pending(limit=10)
    assert stats == {"processed": 0, "merged": 0, "created": 0, "skipped": 1}
    assert reviews.rows[42].occurrence_count == 1      # 0 行链接成功 → 一次都不累加


async def test_create_and_link_orphan_removed_on_lost_race(monkeypatch):
    """新建分支丢竞态:链接 0 行 → 撤掉刚建的队列行并返回 None(不留孤儿缺口)。"""
    low = FakeLowConfStore([_low_conf_row(1)])
    reviews = ReviewStore()
    proc, _ = _processor([], low, reviews, monkeypatch)
    proc._llm = QueueLLM([_normalize_json()])
    base_repo = flywheel_mod.ReviewQueueRepo

    class RacingRepo(base_repo):
        async def pending_candidates(self, limit=50):
            low.rows[1].matched_review_id = 77          # 快照后、新建回写前被抢
            return []

    monkeypatch.setattr(flywheel_mod, "ReviewQueueRepo", RacingRepo)

    stats = await proc.process_pending(limit=10)
    assert stats == {"processed": 0, "merged": 0, "created": 0, "skipped": 1}
    assert reviews.rows == {}                   # 刚建的队列行已撤,不留孤儿缺口
    assert low.rows[1].matched_review_id == 77  # 赢家写入的归并点不丢


async def test_process_pending_counts_and_skips_repeated_failures(monkeypatch, caplog):
    """连续失败 3 次的行记 ERROR 进跳过名单,第 4 轮不再外呼;正常行照常入队。"""
    low = FakeLowConfStore([_low_conf_row(1, raw="毒丸问题"), _low_conf_row(2, raw="好问题")])
    reviews = ReviewStore()
    proc, _ = _processor([], low, reviews, monkeypatch)

    async def poison_normalize(llm, raw_question):
        if raw_question == "毒丸问题":
            raise RuntimeError("upstream down")
        return ("好问题的标准问法", None)

    monkeypatch.setattr(flywheel_mod, "normalize_question", poison_normalize)

    assert await proc.process_pending(limit=10) == {
        "processed": 1, "merged": 0, "created": 1, "skipped": 1}
    assert proc.attempts[1] == 1
    assert await proc.process_pending(limit=10) == {
        "processed": 0, "merged": 0, "created": 0, "skipped": 1}
    assert proc.attempts[1] == 2
    with caplog.at_level(logging.ERROR, logger="app.services.flywheel"):
        assert await proc.process_pending(limit=10) == {
            "processed": 0, "merged": 0, "created": 0, "skipped": 1}
    assert proc.attempts[1] == 3
    assert any(r.levelno >= logging.ERROR and "1" in r.getMessage() for r in caplog.records)

    # 第 4 轮:跳过名单生效,不再尝试(不再外呼/attempts 不再增长),仍计入 skipped
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="app.services.flywheel"):
        assert await proc.process_pending(limit=10) == {
            "processed": 0, "merged": 0, "created": 0, "skipped": 1}
    assert proc.attempts[1] == 3
    assert not caplog.records
    assert low.rows[1].matched_review_id is None
    assert low.rows[2].matched_review_id == 1


async def test_process_one_llm_error_leaves_null_and_false(monkeypatch, caplog):
    """标准化外呼直接抛错 → False、WARN、matched 仍 NULL(下轮重试)。"""
    low = FakeLowConfStore([_low_conf_row(1)])
    reviews = ReviewStore()
    proc, _ = _processor([RuntimeError("upstream down")], low, reviews, monkeypatch)
    with caplog.at_level(logging.WARNING, logger="app.services.flywheel"):
        assert await proc.process_one(1) is False
    assert low.rows[1].matched_review_id is None
    assert not reviews.rows


async def test_process_one_missing_row_returns_false(monkeypatch):
    proc, _ = _processor([], FakeLowConfStore([]), ReviewStore(), monkeypatch)
    assert await proc.process_one(999) is False


async def test_original_question_preferred_over_raw(monkeypatch):
    """标准化输入优先 original_question(ch04 G4:检索闸 raw 只是工具关键词)。"""
    low = FakeLowConfStore([_low_conf_row(1, raw="猫砂盆 退货", original="这个猫砂盆咋退呀")])
    reviews = ReviewStore()
    proc, _ = _processor([], low, reviews, monkeypatch)
    llm = QueueLLM([_normalize_json()])
    proc._llm = llm
    assert await proc.process_one(1) is True
    assert llm.seen[0][1].content == "这个猫砂盆咋退呀"


async def test_flywheel_model_from_settings(monkeypatch):
    """处理器构造模型的 model 取 settings.flywheel_model,空则 llm_model,temperature=0。"""
    captured = {}

    def fake_get_chat_model(settings, temperature=None, model=None):
        captured.update(temperature=temperature, model=model)
        return QueueLLM([_normalize_json()])

    monkeypatch.setattr(flywheel_mod, "get_chat_model", fake_get_chat_model)
    proc = FlywheelProcessor(FakeSessionFactory(), None,
                             _settings(llm_model="base-model", flywheel_model="fly-model"))
    assert captured == {"temperature": 0, "model": "fly-model"}
    assert proc._llm is not None

    captured.clear()
    FlywheelProcessor(FakeSessionFactory(), None, _settings(llm_model="base-model"))
    assert captured == {"temperature": 0, "model": "base-model"}


# ── 两条原子写仓储方法(真库)──────────────────────────────────────────


@pytest.fixture
async def clean_ch09_tables(session_factory):
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.execute(text("DELETE FROM review_queue"))
        await s.commit()
    yield session_factory


@pytest.mark.integration
async def test_create_and_link_writes_both_rows_in_one_commit(clean_ch09_tables):
    """INSERT review_queue + UPDATE low_conf.matched_review_id 同一 session 一次提交。"""
    async with clean_ch09_tables() as s:
        lc = await LowConfidenceRepo(s).insert(
            conversation_id=None, raw_question="猫砂盆怎么退", source="self_check", reason="r")
    async with clean_ch09_tables() as s:
        repo = ReviewQueueRepo(s)
        rid = await repo.create_and_link(low_conf_id=lc, normalized_question="猫砂盆怎么退货",
                                         ai_suggested_answer="以平台规则为准")
        assert rid >= 1
    async with clean_ch09_tables() as s:
        row = await ReviewQueueRepo(s).get(rid)
        lc_row = await LowConfidenceRepo(s).get(lc)
    assert (row.normalized_question, row.ai_suggested_answer, row.occurrence_count,
            row.review_status) == ("猫砂盆怎么退货", "以平台规则为准", 1, "待审")
    assert lc_row.matched_review_id == rid


@pytest.mark.integration
async def test_increment_and_link_bumps_count_and_links(clean_ch09_tables):
    """命中:occurrence_count +1、状态不变、low_conf 行指向命中行。"""
    async with clean_ch09_tables() as s:
        lc = await LowConfidenceRepo(s).insert(
            conversation_id=None, raw_question="q", source="self_check", reason="r")
        rid = await ReviewQueueRepo(s).create(normalized_question="猫砂盆怎么退货",
                                             ai_suggested_answer=None)
        assert await ReviewQueueRepo(s).reject(rid) is True
    async with clean_ch09_tables() as s:
        await ReviewQueueRepo(s).increment_and_link(low_conf_id=lc, review_id=rid)
    async with clean_ch09_tables() as s:
        row = await ReviewQueueRepo(s).get(rid)
        lc_row = await LowConfidenceRepo(s).get(lc)
    assert (row.occurrence_count, row.review_status) == (2, "驳回")
    assert lc_row.matched_review_id == rid


@pytest.mark.integration
async def test_increment_and_link_lost_race_rolls_back_count(clean_ch09_tables):
    """条件回写丢竞态(行已归并)→ 返回 False 且计数一并回滚,绝不重复累加。"""
    async with clean_ch09_tables() as s:
        lc = await LowConfidenceRepo(s).insert(
            conversation_id=None, raw_question="q", source="self_check", reason="r")
        repo = ReviewQueueRepo(s)
        winner = await repo.create(normalized_question="赢家缺口", ai_suggested_answer=None)
        await LowConfidenceRepo(s).set_matched(lc, winner)   # 另一路径已抢先归并
    async with clean_ch09_tables() as s:
        assert await ReviewQueueRepo(s).increment_and_link(low_conf_id=lc,
                                                          review_id=winner) is False
    async with clean_ch09_tables() as s:
        row = await ReviewQueueRepo(s).get(winner)
        lc_row = await LowConfidenceRepo(s).get(lc)
    assert row.occurrence_count == 1                # 计数随事务回滚,没被重复 +1
    assert lc_row.matched_review_id == winner       # 赢家的归并点原样保留


@pytest.mark.integration
async def test_create_and_link_lost_race_leaves_no_orphan(clean_ch09_tables):
    """新建分支丢竞态 → 返回 None,刚建的队列行被撤销(不留孤儿缺口)。"""
    async with clean_ch09_tables() as s:
        lc = await LowConfidenceRepo(s).insert(
            conversation_id=None, raw_question="q", source="self_check", reason="r")
        winner = await ReviewQueueRepo(s).create(normalized_question="赢家缺口",
                                                 ai_suggested_answer=None)
        await LowConfidenceRepo(s).set_matched(lc, winner)   # 新建回写前已被抢先
    async with clean_ch09_tables() as s:
        assert await ReviewQueueRepo(s).create_and_link(
            low_conf_id=lc, normalized_question="输家缺口", ai_suggested_answer=None) is None
    async with clean_ch09_tables() as s:
        rows, total = await ReviewQueueRepo(s).list()
        lc_row = await LowConfidenceRepo(s).get(lc)
    assert total == 1 and [r.id for r in rows] == [winner]   # 输家新建的行已撤
    assert lc_row.matched_review_id == winner
