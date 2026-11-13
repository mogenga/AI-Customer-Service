# tests/test_review_api.py
"""审核后台 API(ch09 T8):队列列表/详情/通过写回/驳回。

路由级测试:直挂 create_review_router + ASGITransport 同事件循环(同 test_tickets_api 惯例)。
通过流走真 MySQL;向量化经工厂注入缝(vectorize)替换——成功例注入真 run_phase_b + 假
embedder + 随机 Milvus 集合,钉「写库 + 向量化都成功才置通过」的完整链路;失败例注入抛错
callable,钉回滚后 502、状态仍「待审」、pending chunk 被删。

警告:本文件会清空 review_queue / low_confidence_questions(与 test_ch09_repos 同款提醒)。
"""
from datetime import datetime

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text

from app.api.routes_review import create_review_router
from app.core.config import Settings
from app.db.models import KnowledgeChunkORM
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.main import create_app
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from app.repositories.low_confidence import LowConfidenceRepo
from app.repositories.review_queue import ReviewQueueRepo
from app.services.session_store import InMemorySessionStore
from tests.fakes import ScriptedChatModel
from tests.test_vectorize_job import FakeEmbedder

SNAPSHOT = [
    {"n": 1, "chunk_id": 7, "section_path": "退货政策 > 退换货运费承担",
     "question": "退货运费谁承担", "answer": "质量问题由商家承担", "score": 0.91},
    {"n": 2, "chunk_id": 9, "section_path": "售后手册 > MH-HP12 恒温",
     "question": "恒温多少度", "answer": "38℃", "score": 0.55},
]

QUEUE_FIELDS = {"id", "normalized_question", "ai_suggested_answer", "occurrence_count",
                "review_status", "approved_answer", "created_at", "updated_at"}
RAW_FIELDS = {"id", "raw_question", "original_question", "source", "reason",
              "retrieved_chunks", "created_at"}


def _settings(**over) -> Settings:
    """embed_dim=8 与 FakeEmbedder/测试 Milvus 集合对齐;真实 1024 会让向量校验炸。"""
    kw = dict(_env_file=None, llm_base_url="https://x", llm_api_key="k", llm_model="m",
              embed_api_key="sk-test", embed_dim=8, embed_batch_size=4)
    kw.update(over)
    return Settings(**kw)


def _client(session_factory, vectorize=None) -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(create_review_router(session_factory, _settings(), vectorize=vectorize))
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://t")


@pytest.fixture
async def clean_review_tables(session_factory, clean_knowledge_tables):
    """三表隔离:topic_classifications 先删(FK→low_confidence),再 low_confidence(FK→review_queue),最后 review_queue。"""
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.execute(text("DELETE FROM review_queue"))
        await s.commit()
    yield session_factory


async def _seed_queue(factory, *, question="猫砂盆怎么退", suggested="按售后退",
                      raw: list[tuple[str, str | None, list | None]] | None = None) -> int:
    """建一条待审缺口;raw 每项 (原话, original_question, 召回快照) 归并到该缺口下。"""
    async with factory() as s:
        rid = await ReviewQueueRepo(s).create(normalized_question=question,
                                              ai_suggested_answer=suggested)
        if raw:
            lc = LowConfidenceRepo(s)
            for text_, original, snapshot in raw:
                lc_id = await lc.insert(conversation_id=None, raw_question=text_,
                                        source="self_check", reason="证据不足",
                                        original_question=original,
                                        retrieved_chunks=snapshot)
                await lc.set_matched(lc_id, rid)
    return rid


async def _chunks(factory) -> list[KnowledgeChunkORM]:
    async with factory() as s:
        return await KnowledgeChunkRepo(s).list_all()


# ── 队列列表 / 详情 ──


@pytest.mark.integration
async def test_queue_list_and_detail(clean_review_tables):
    """列表字段齐、按出现次数降序、status 过滤同口径;详情带 raws,retrieved_chunks 原样透传
    (NULL 仍是 None);未知 id 404。"""
    factory = clean_review_tables
    rid = await _seed_queue(
        factory, question="猫砂盆怎么退", suggested="按售后退",
        raw=[("猫砂盆能退吗", "这个猫砂盆能退吗", SNAPSHOT),
             ("猫砂盆怎么退货", None, None)])
    async with factory() as s:
        repo = ReviewQueueRepo(s)
        low = await repo.create(normalized_question="发票怎么开", ai_suggested_answer=None)
        await repo.reject(low)
        for _ in range(2):
            await repo.increment(rid)          # 出现 3 次 → 排第一

    async with _client(factory) as http:
        body = (await http.get("/api/review/queue")).json()
        assert set(body) == {"total", "page", "page_size", "items"}
        assert (body["total"], body["page"], body["page_size"]) == (2, 1, 20)
        assert [i["id"] for i in body["items"]] == [rid, low]
        item = body["items"][0]
        assert set(item) == QUEUE_FIELDS
        assert (item["normalized_question"], item["ai_suggested_answer"]) == ("猫砂盆怎么退", "按售后退")
        assert (item["occurrence_count"], item["review_status"]) == (3, "待审")
        assert item["approved_answer"] is None
        for key in ("created_at", "updated_at"):
            parsed = datetime.fromisoformat(item[key])
            assert parsed == parsed.replace(microsecond=0)   # 秒级精度,无微秒尾巴

        # status 过滤:驳回页签只看 low
        rejected = (await http.get("/api/review/queue", params={"status": "驳回"})).json()
        assert (rejected["total"], [i["id"] for i in rejected["items"]]) == (1, [low])

        # 分页夹紧(同 faith-cases):负值不落到 SQL LIMIT,响应回显夹紧后的有效值
        clamped = await http.get("/api/review/queue", params={"page": -3, "page_size": -5})
        assert clamped.status_code == 200
        assert (clamped.json()["page"], clamped.json()["page_size"]) == (1, 1)

        detail = (await http.get(f"/api/review/queue/{rid}")).json()
        assert set(detail) == QUEUE_FIELDS | {"raws"}
        assert detail["normalized_question"] == "猫砂盆怎么退"
        raws = detail["raws"]
        assert all(set(r) == RAW_FIELDS for r in raws)
        assert [r["raw_question"] for r in raws] == ["猫砂盆能退吗", "猫砂盆怎么退货"]
        assert raws[0]["retrieved_chunks"] == SNAPSHOT          # JSON 列原样带出
        assert raws[0]["original_question"] == "这个猫砂盆能退吗"
        assert raws[1]["retrieved_chunks"] is None              # 没走检索 → NULL → None
        assert {r["source"] for r in raws} == {"self_check"}
        assert raws[0]["reason"] == "证据不足"

        assert (await http.get("/api/review/queue/999999999")).status_code == 404


# ── 通过:写库 + 向量化 ──


@pytest.mark.integration
async def test_approve_writes_chunk_and_flips_status(clean_review_tables, milvus_client):
    """真链路:插知识块 → 真 run_phase_b(假 embedder + 随机 Milvus 集合)→ 状态「通过」;
    块字段按 spec D15 逐字,向量已进 Milvus。答案两端空白剥掉。"""
    factory = clean_review_tables
    client, collection = milvus_client
    store = KnowledgeVectorStore(client, collection, dim=8)
    await store.ensure_collection()

    async def vectorize() -> int:
        return await run_phase_b(VectorizeDeps(
            session_factory=factory, store=store, embedder=FakeEmbedder(), dim=8, batch_size=4))

    rid = await _seed_queue(factory, question="猫砂盆怎么退", suggested="按售后退")
    async with _client(factory, vectorize) as http:
        r = await http.post(f"/api/review/queue/{rid}/approve",
                            json={"approved_answer": "  签收后 7 天内可退  "})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and len(body["chunk_ids"]) == 1

    chunks = await _chunks(factory)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.id == body["chunk_ids"][0]
    assert (chunk.category, chunk.questions) == ("待补知识", "猫砂盆怎么退")
    assert chunk.answer == "签收后 7 天内可退"
    assert (chunk.section_path, chunk.content_type, chunk.is_key_clause) == (
        "人工审核补充", "faq", 0)
    assert chunk.vectorize_status == "done"                  # 向量化成功才置 done
    assert chunk.vector_id == str(chunk.id)
    assert await store.count() == 1

    async with factory() as s:
        row = await ReviewQueueRepo(s).get(rid)
    assert (row.review_status, row.approved_answer) == ("通过", "签收后 7 天内可退")


@pytest.mark.integration
async def test_approve_is_idempotent_when_chunk_already_exists(clean_review_tables):
    """I2:502 重试时上次的块可能仍在(回滚与状态翻转之间崩溃/回滚失败)——同归一化三元组
    已存在就不再插第二份,向量化照跑(此处 no-op),状态照常翻「通过」。"""
    factory = clean_review_tables
    rid = await _seed_queue(factory, question="猫砂盆怎么退")
    async with factory() as s:
        [existing_id] = await KnowledgeChunkRepo(s).insert_chunks([
            KnowledgeChunkORM(category="待补知识", questions="猫砂盆怎么退",
                              answer="签收后 7 天内可退", section_path="人工审核补充",
                              content_type="faq", is_key_clause=0, vectorize_status="done")])

    async def ok_vectorize() -> int:
        return 1

    async with _client(factory, ok_vectorize) as http:
        r = await http.post(f"/api/review/queue/{rid}/approve",
                            json={"approved_answer": "  签收后 7 天内可退  "})
    assert r.status_code == 200
    assert r.json() == {"ok": True, "chunk_ids": []}         # 没插新块

    chunks = await _chunks(factory)
    assert [c.id for c in chunks] == [existing_id]           # 仍只有原来那一份
    async with factory() as s:
        row = await ReviewQueueRepo(s).get(rid)
    assert (row.review_status, row.approved_answer) == ("通过", "签收后 7 天内可退")


@pytest.mark.integration
async def test_approve_vectorize_failure_rolls_back(clean_review_tables, caplog):
    """向量化失败 → 502;本次插入的 pending chunk 被删,缺口仍「待审」、答案未落;
    服务端留下带原始异常栈的 WARNING(M-a:502 本身不带 traceback,排查靠这条日志)。"""
    factory = clean_review_tables

    async def failing_vectorize() -> int:
        raise RuntimeError("embedding upstream down")

    rid = await _seed_queue(factory, question="猫砂盆怎么退")
    async with _client(factory, failing_vectorize) as http:
        r = await http.post(f"/api/review/queue/{rid}/approve",
                            json={"approved_answer": "签收后 7 天内可退"})
    assert r.status_code == 502
    assert r.json()["detail"] == "写回知识库失败(检查嵌入上游/Milvus),状态未变可重试"
    assert await _chunks(factory) == []
    async with factory() as s:
        row = await ReviewQueueRepo(s).get(rid)
    assert (row.review_status, row.approved_answer) == ("待审", None)

    warnings = [rec for rec in caplog.records
                if rec.levelname == "WARNING" and "审核通过向量化失败" in rec.getMessage()]
    assert warnings and warnings[0].exc_info is not None      # 带原始异常栈
    assert str(rid) in warnings[0].getMessage()


@pytest.mark.integration
async def test_approve_rollback_failure_still_502_and_logs_ids(
        clean_review_tables, monkeypatch, caplog):
    """回滚自身失败:仍 502(不把原始故障掩盖成 500),ERROR 日志带 chunk id 提示人工清理。"""
    factory = clean_review_tables

    async def failing_vectorize() -> int:
        raise RuntimeError("milvus down")

    async def broken_delete(self, ids):
        raise RuntimeError("db down too")

    monkeypatch.setattr(KnowledgeChunkRepo, "delete_by_ids", broken_delete)
    rid = await _seed_queue(factory, question="猫砂盆怎么退")
    try:
        async with _client(factory, failing_vectorize) as http:
            r = await http.post(f"/api/review/queue/{rid}/approve",
                                json={"approved_answer": "签收后 7 天内可退"})
        assert r.status_code == 502
        assert r.json()["detail"] == "写回知识库失败(检查嵌入上游/Milvus),状态未变可重试"
        errors = [rec for rec in caplog.records if rec.levelname == "ERROR"]
        assert any("人工" in rec.getMessage() and rec.args for rec in errors)
    finally:
        # 回滚坏掉后残留的 pending 块:清掉,不给后续测试留脏数据
        async with factory() as s:
            await s.execute(text("DELETE FROM knowledge_chunks"))
            await s.commit()


@pytest.mark.integration
async def test_approve_requires_pending_and_nonempty_answer(clean_review_tables):
    """不存在 404;纯空白答案 422;已通过再审 409(带当前状态);校验失败都不写知识库。"""
    factory = clean_review_tables

    async def ok_vectorize() -> int:
        return 1

    rid = await _seed_queue(factory, question="猫砂盆怎么退")
    async with _client(factory, ok_vectorize) as http:
        assert (await http.post("/api/review/queue/999999999/approve",
                                json={"approved_answer": "答案"})).status_code == 404
        for blank in ("", "   ", "\n\t "):
            r = await http.post(f"/api/review/queue/{rid}/approve",
                                json={"approved_answer": blank})
            assert r.status_code == 422, blank
        assert await _chunks(factory) == []                  # 422 未插块

        first = await http.post(f"/api/review/queue/{rid}/approve",
                                json={"approved_answer": "签收后 7 天内可退"})
        assert first.status_code == 200
        again = await http.post(f"/api/review/queue/{rid}/approve",
                                json={"approved_answer": "另一个答案"})
        assert again.status_code == 409
        assert "通过" in again.json()["detail"]               # 回显当前状态
        assert len(await _chunks(factory)) == 1               # 二次审核未再写知识


@pytest.mark.integration
async def test_approve_concurrent_status_change_returns_409(clean_review_tables, monkeypatch):
    """读完行、向量化期间状态被他人改走:条件回写命中 0 行 → 409 提示知识已写入需人工核对。"""
    factory = clean_review_tables

    async def ok_vectorize() -> int:
        return 1

    async def lose_race(self, review_id, approved_answer):
        return False

    rid = await _seed_queue(factory, question="猫砂盆怎么退")
    monkeypatch.setattr(ReviewQueueRepo, "approve", lose_race)
    async with _client(factory, ok_vectorize) as http:
        r = await http.post(f"/api/review/queue/{rid}/approve",
                            json={"approved_answer": "签收后 7 天内可退"})
    assert r.status_code == 409
    assert r.json()["detail"] == "状态已被他人变更;知识已写入,请人工核对"
    assert len(await _chunks(factory)) == 1                  # 知识保留,等待人工核对


# ── 驳回 ──


@pytest.mark.integration
async def test_reject_only_from_pending(clean_review_tables):
    """待审可驳回;驳回后详情可读;再驳 409;未知 id 404;不写知识库。"""
    factory = clean_review_tables
    rid = await _seed_queue(factory, question="猫砂盆怎么退",
                            raw=[("猫砂盆能退吗", None, SNAPSHOT)])
    async with _client(factory) as http:
        r = await http.post(f"/api/review/queue/{rid}/reject")
        assert r.status_code == 200
        assert r.json() == {"ok": True}

        detail = (await http.get(f"/api/review/queue/{rid}")).json()
        assert detail["review_status"] == "驳回"
        assert len(detail["raws"]) == 1                      # 驳回后原话仍可复盘

        again = await http.post(f"/api/review/queue/{rid}/reject")
        assert again.status_code == 409
        assert "驳回" in again.json()["detail"]
        assert (await http.post("/api/review/queue/999999999/reject")).status_code == 404
    assert await _chunks(factory) == []                      # 驳回不写知识库


# ── 装配:仅生产形态挂载 ──


def test_review_router_mounts_only_in_production_form():
    """/api/review 只在自建引擎的生产形态挂载;InMemory 单测形态不挂(行为零变化)。

    路由表在 FastAPI 0.141 里以 _IncludedRouter 惰性收录(无 .path),改经 OpenAPI
    路径表断言挂载面。
    """
    settings = _settings()
    production = create_app(settings, chat_model=ScriptedChatModel(pieces=["ok"]))
    assert "/api/review/queue" in production.openapi()["paths"]
    assert "/api/review/eval-runs" in production.openapi()["paths"]   # T12 趋势接口同文件
    assert "/api/review/intent-cost" in production.openapi()["paths"]   # T13 意图成本同文件

    in_memory = create_app(settings, chat_model=ScriptedChatModel(pieces=["ok"]),
                           store=InMemorySessionStore())
    assert "/api/review/queue" not in in_memory.openapi()["paths"]
    assert "/api/review/eval-runs" not in in_memory.openapi()["paths"]
    assert "/api/review/intent-cost" not in in_memory.openapi()["paths"]


async def test_langfuse_link_hidden_when_unconfigured():
    """未配置 Langfuse → configured=false 且不给 url(页面据此隐藏入口)。"""
    async def _kaboom():  # pragma: no cover — 不应被调用
        raise AssertionError("db 不应被触")
    app = FastAPI()
    app.include_router(create_review_router(_kaboom, _settings()))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as http:
        body = (await http.get("/api/review/langfuse")).json()
    assert body == {"configured": False, "url": None}


async def test_langfuse_link_exposes_base_url_only():
    """配置齐 → 给出 base_url;响应里不得出现 secret key。"""
    settings = _settings(langfuse_public_key="pk-lf-test",
                         langfuse_secret_key="sk-lf-secret",
                         langfuse_base_url="http://lf.local:3000")

    async def _kaboom():  # pragma: no cover
        raise AssertionError("db 不应被触")
    app = FastAPI()
    app.include_router(create_review_router(_kaboom, settings))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as http:
        resp = await http.get("/api/review/langfuse")
    assert resp.json() == {"configured": True, "url": "http://lf.local:3000"}
    assert "sk-lf-secret" not in resp.text and "pk-lf-test" not in resp.text
