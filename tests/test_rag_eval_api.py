# tests/test_rag_eval_api.py
"""GET /api/rag-eval 只读不重算;缺失/坏 JSON → present=false+hint;半份 → present=true。
faith-cases 列表/处置;resolution 空串 422。

报告端点不触 DB:路由级测试传 session_factory=None + tmp_path 产物路径(注入缝,
见 create_rag_eval_router docstring),全 hermetic;faith-cases/resolve 真跑 MySQL
(integration),表隔离沿用 test_faith_cases_repo 的 clean_faith_cases 惯例。
"""
import json
from datetime import datetime

import httpx
import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from sqlalchemy import text

from app.api.routes_rag_eval import create_rag_eval_router
from app.core.artifact import write_rag_eval_atomic
from app.core.config import Settings
from app.db.models import FaithCaseORM
from app.repositories.faith_cases import FaithCasesRepo
from tests.test_faith_cases_repo import CITATIONS_V1, case_kwargs


def _stub_settings():
    return Settings(_env_file=None, llm_base_url="https://x", llm_api_key="k", llm_model="m")


def _client(session_factory, artifact_path) -> httpx.AsyncClient:
    """路由级构造(同 test_kb_api 惯例):直挂 router + ASGITransport 同事件循环。

    report 三用例不触 DB,session_factory 传 None 即可(422 校验也先于开 session)。
    """
    app = FastAPI()
    app.include_router(create_rag_eval_router(
        session_factory, _stub_settings(), artifact_path=artifact_path))
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://t")


# 全份产物形态(meta/retrieval/generation/kpis 齐;数字随手编,结构对齐 T16 真产物)
_FULL = {"meta": {"eval_set_count": 50, "chunk_count": 43, "judge_model": "judge-x"},
         "retrieval": {"dense": {"A_policy": {"mrr": 1.0}}, "bm25": {"A_policy": {"mrr": 0.8}}},
         "generation": {"kpis": {"answer_coverage": 0.925},
                        "faithfulness_cases": []},
         "kpis": {"best_mrr": 1.0, "best_mrr_strategy": "hybrid_rerank",
                  "colloquial_mrr_gain": 0.075, "oob_correct_rate": 0.8}}
# generation=null 的半份(裁判上游挂):T16 429 窗口真出过的形态
_PARTIAL = {**_FULL, "generation": None}


# ── GET /api/rag-eval:只读产物(report 不触 DB,hermetic)──


async def test_report_present_false_when_missing(tmp_path):
    """产物文件不存在 → present=false + hint(页面据此显示「去跑一次」),而非 404/500。"""
    async with _client(None, tmp_path / "rag_eval.json") as http:
        r = await http.get("/api/rag-eval")
    assert r.status_code == 200
    body = r.json()
    assert body["present"] is False
    assert "make eval-rag" in body["hint"]


async def test_report_returns_artifact_verbatim(tmp_path):
    """只读不变量机械钉:GET 响应体与磁盘文件 JSON 逐字段相等(present 包装除外),
    防未来有人在路由层「顺手重算」——web 层任何指标都只能来自产物文件。"""
    p = tmp_path / "rag_eval.json"
    write_rag_eval_atomic(_FULL, p)
    async with _client(None, p) as http:
        r = await http.get("/api/rag-eval")
    assert r.status_code == 200
    body = r.json()
    on_disk = json.loads(p.read_text(encoding="utf-8"))
    assert body["present"] is True
    assert set(body) == set(on_disk) | {"present"}   # 不多字段(没算新东西)不少字段
    for key, value in on_disk.items():
        assert body[key] == value, f"字段 {key} 与磁盘产物不一致"


async def test_report_partial_generation(tmp_path):
    """半份产物(generation=null)也是 present=true:生成段「本次未完成」由页面判,
    API 照样原样透出。"""
    p = tmp_path / "rag_eval.json"
    write_rag_eval_atomic(_PARTIAL, p)
    async with _client(None, p) as http:
        body = (await http.get("/api/rag-eval")).json()
    assert body["present"] is True
    assert body["generation"] is None
    assert body["kpis"]["best_mrr"] == 1.0           # 其余字段照常透出


# ── faith-cases:列表分页/过滤 + 人工处置(真 MySQL)──


@pytest.fixture
async def clean_faith_cases(session_factory):
    """台账表隔离:每测试前清空(persistent DB 共享,同 test_faith_cases_repo 惯例)。

    警告:faith_cases 是 T20 验收数据——跑过本文件即被清空(连人工处置记录一起),
    对演示库慎跑。
    """
    async with session_factory() as s:
        await s.execute(text("DELETE FROM faith_cases"))
        await s.commit()
    yield session_factory


async def _seed_three(factory):
    """预置三行:A01/A03 未解决 + A02 已解决(带处置说明),覆盖两种页签。"""
    async with factory() as s:
        repo = FaithCasesRepo(s)
        await repo.upsert_case(**case_kwargs("A01"))
        await repo.upsert_case(**case_kwargs("A02"))
        await repo.upsert_case(**case_kwargs("A03"))
        a02 = (await s.execute(
            sa.select(FaithCaseORM.id).where(FaithCaseORM.eval_id == "A02"))).scalar_one()
        await repo.set_resolution(a02, "已解决", "补齐了 MH 手册对应节")


@pytest.mark.integration
async def test_faith_cases_pagination_and_status_filter(clean_faith_cases, tmp_path):
    """分页切片 + status 页签过滤 + stats 累计行;items 序列化字段对齐 T18 页面形态。"""
    await _seed_three(clean_faith_cases)
    async with _client(clean_faith_cases, tmp_path / "rag_eval.json") as http:
        r = await http.get("/api/rag-eval/faith-cases", params={"page": 1, "page_size": 2})
        assert r.status_code == 200
        body = r.json()
        assert (body["total"], body["page"], body["page_size"]) == (3, 1, 2)
        assert len(body["items"]) == 2
        assert [i["eval_id"] for i in body["items"]] == ["A03", "A02"]  # last_seen_at desc, id desc
        assert body["stats"] == {"未解决": 2, "已解决": 1, "无需解决": 0,
                                 "total_cases": 3, "total_seen": 3}

        # 第二页吃剩下的 A01
        body2 = (await http.get("/api/rag-eval/faith-cases",
                                params={"page": 2, "page_size": 2})).json()
        assert [i["eval_id"] for i in body2["items"]] == ["A01"]

        # status 过滤:已解决页签只看 A02,处置说明/处置时间在
        solved = (await http.get("/api/rag-eval/faith-cases",
                                 params={"status": "已解决"})).json()
        assert solved["total"] == 1
        row = solved["items"][0]
        assert (row["eval_id"], row["status"]) == ("A02", "已解决")
        assert row["resolution"] == "补齐了 MH 手册对应节"
        assert row["resolved_at"] is not None

    # 序列化形态钉:15 个字段齐(对齐 T18 页面要展示的),datetime 秒级 isoformat,
    # citations JSON 原样透传
    expected_fields = {"id", "eval_id", "bucket", "query", "strategy", "answer", "reason",
                       "citations", "judge_model", "status", "seen_count",
                       "first_seen_at", "last_seen_at", "resolution", "resolved_at"}
    assert set(body["items"][0]) == expected_fields
    assert body["items"][0]["seen_count"] == 1
    assert body["items"][0]["citations"] == CITATIONS_V1
    assert body["items"][0]["resolution"] is None          # 未解决行没有处置说明
    parsed = datetime.fromisoformat(body["items"][0]["first_seen_at"])
    assert parsed == parsed.replace(microsecond=0)          # 秒级精度,无微秒尾巴


@pytest.mark.integration
async def test_faith_cases_page_params_clamped(clean_faith_cases, tmp_path):
    """page/page_size 双侧夹紧在 API 层:负值会编出 LIMIT -10,-5 → MySQL 1064 → 500
    (T3 评审修正);上限 50 防一页拖全表。响应回显夹紧后的有效值。"""
    async with _client(clean_faith_cases, tmp_path / "rag_eval.json") as http:
        r = await http.get("/api/rag-eval/faith-cases", params={"page": -3, "page_size": -5})
        assert r.status_code == 200                          # 不炸 500 即夹紧生效
        body = r.json()
        assert (body["page"], body["page_size"]) == (1, 1)
        big = (await http.get("/api/rag-eval/faith-cases",
                              params={"page": 0, "page_size": 999})).json()
        assert (big["page"], big["page_size"]) == (1, 50)


async def test_resolve_requires_nonempty_resolution(tmp_path):
    """resolution 空串/纯空白 → 422(strip 后判);status 出白名单 → pydantic 422。
    校验先于开 session,hermetic(session_factory=None 不被触)。"""
    async with _client(None, tmp_path / "rag_eval.json") as http:
        r = await http.post("/api/rag-eval/faith-cases/1/resolve",
                            json={"status": "已解决", "resolution": ""})
        assert r.status_code == 422
        assert "处置说明必填" in r.json()["detail"]
        assert (await http.post(
            "/api/rag-eval/faith-cases/1/resolve",
            json={"status": "已解决", "resolution": "   "})).status_code == 422
        assert (await http.post(
            "/api/rag-eval/faith-cases/1/resolve",
            json={"status": "随便写的", "resolution": "说明"})).status_code == 422


@pytest.mark.integration
async def test_resolve_unknown_id_404(clean_faith_cases, tmp_path):
    """空台账上处置不存在的个案 → 404(repo False 透传),detail 点名 id。"""
    async with _client(clean_faith_cases, tmp_path / "rag_eval.json") as http:
        r = await http.post("/api/rag-eval/faith-cases/999999999/resolve",
                            json={"status": "无需解决", "resolution": "查无此案"})
    assert r.status_code == 404
    assert "999999999" in r.json()["detail"]


@pytest.mark.integration
async def test_resolve_marks_case_resolved(clean_faith_cases, tmp_path):
    """处置成功路径:ok=True 落库;说明 strip 后存;已解决页签可见该行。"""
    await _seed_three(clean_faith_cases)
    # 处置目标 = A01 的真 id(自增值跨运行不复位,不能硬编码 1)
    async with clean_faith_cases() as s:
        a01 = (await s.execute(
            sa.select(FaithCaseORM.id).where(FaithCaseORM.eval_id == "A01"))).scalar_one()
    async with _client(clean_faith_cases, tmp_path / "rag_eval.json") as http:
        r = await http.post(
            f"/api/rag-eval/faith-cases/{a01}/resolve",
            json={"status": "无需解决", "resolution": "  手册里就是这么写的  "})
        assert r.status_code == 200
        assert r.json() == {"ok": True}
        row = (await http.get("/api/rag-eval/faith-cases",
                              params={"status": "无需解决"})).json()["items"][0]
    assert row["status"] == "无需解决"
    assert row["resolution"] == "手册里就是这么写的"          # 两端空白剥掉
    assert row["resolved_at"] is not None
