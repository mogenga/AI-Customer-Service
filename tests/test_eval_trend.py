# tests/test_eval_trend.py
"""ch09 T12 评估趋势:run_trend 指标口径 / 全失败不落零 / eval_runs 落表 / 轮次接口 / 定时器。

run_trend 的检索经 monkeypatch 替换 `_search`(真 `_search` 要 MySQL+Milvus+embedding);
生成与裁判经 `deps` 注入 fake 模型——指标用例零外呼、零 DB。API 用例用 fake 仓储
(monkeypatch `routes_review.EvalRunRepo`)+ fake session,不碰 MySQL。

指标口径与 ch04 逐字一致:跨文档题按证据组算(ranks_per_group → recall_at/rr),均值只
覆盖「评上了」的题;检索返回 None 的题与生成/裁判未评上的题都不进分母、只计 skipped;
全仓无一条可评分样本时抛 RuntimeError,绝不落一片 0.00。
"""
import asyncio
import json
import logging
from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage
from sqlalchemy import text

import app.api.routes_review as routes_review
import evals.run_rag_eval as rag_eval
from app.api.routes_review import create_review_router
from app.core.config import Settings
from app.core.jobs import JobBusyError
from app.jobs import eval_trend as eval_trend_mod
from app.jobs.eval_trend import run_eval_trend, run_eval_trend_timer
from app.services.session_store import InMemorySessionStore
from tests.fakes import ScriptedChatModel

# 五道可答桶 + 一道库外桶:库外桶(D_oob)不参趋势。
CASES = [
    {"id": "A01", "bucket": "A_policy", "query": "问题一", "expect_section": ["政策"]},
    {"id": "A02", "bucket": "A_policy", "query": "问题二", "expect_section": ["政策"]},
    {"id": "B01", "bucket": "B_model", "query": "问题三", "expect_section": ["型号"]},
    {"id": "C01", "bucket": "C_colloquial", "query": "问题四", "expect_section": ["口语"]},
    {"id": "E01", "bucket": "E_multi", "query": "问题五",
     "expect_sections_all": [["运费承担"], ["换货运费"]]},
    {"id": "D01", "bucket": "D_oob", "query": "库外问题", "should_refuse": True},
]


def _hit(n, section_path):
    return {"n": n, "chunk_id": n, "section_path": section_path,
            "question": "q", "answer": "a", "category": "c", "score": 0.9}


# A01 命中第 1 名;C01 检索失败(None);A02 空结果(0 分,仍参平均);
# B01 命中第 2 名;E01 两组证据(第 1、3 名)。
HITS = {
    "A01": [_hit(1, "政策 > 退货")],
    "A02": [],
    "B01": [_hit(1, "其他 > 无关"), _hit(2, "型号 > X1")],
    "E01": [_hit(1, "运费承担 > 买家"), _hit(2, "其他 > 无关"), _hit(3, "换货运费 > 商家")],
}


class _FakeLLM:
    """答案生成假件:按「用户问题:」后的问句查表;fail 集合里的题抛错(未评上)。"""

    def __init__(self, fail: set[str] | None = None) -> None:
        self._fail = fail or set()

    async def ainvoke(self, messages):
        query = messages[-1].content.rsplit("用户问题:", 1)[-1]
        if query in self._fail:
            raise RuntimeError("上游挂了")
        return AIMessage(content=f"回答:{query}")


class _FakeJudge:
    """忠实度裁判假件:按用户问题给 verdict(judge_answer 只认 faithful/hallucination)。"""

    def __init__(self, verdicts: dict[str, str]) -> None:
        self._verdicts = verdicts

    async def ainvoke(self, messages):
        query = messages[-1].content.split("【用户问题】\n", 1)[1].split("\n", 1)[0]
        return AIMessage(content=json.dumps(
            {"verdict": self._verdicts[query], "reason": "r"}, ensure_ascii=False))


@pytest.fixture(autouse=True)
def _fast_try(monkeypatch):
    """_try 的重试退避是 2s 真睡:测试换成单次尝试版,失败路径语义不变。

    只换 `_try`,**不换 `_errs`**:记账隔离本身是被测契约(test_run_trend_isolates_errs)。
    """
    async def fast_try(factory, label):
        try:
            return await factory()
        except Exception:  # noqa: BLE001 — 与真 _try 一致:失败 = 未评上
            rag_eval._errs.append(label)
            return None

    monkeypatch.setattr(rag_eval, "_try", fast_try)


def _deps(**overrides) -> dict:
    deps = {"store": object(), "reranker": object(), "embedder": object(),
            "llm": _FakeLLM(), "judge": _FakeJudge({}),
            "cases": CASES,
            "settings": SimpleNamespace(embed_dim=8, hybrid_candidates=50,
                                        judge_model="", llm_model="m")}
    deps.update(overrides)
    return deps


# ── run_trend:指标聚合 ──


async def test_run_trend_computes_metrics_with_fakes(monkeypatch):
    """A01 1.0 / A02 0 / B01 0.5 / C01 检索失败 / E01 组内 1 与 1/3:
    recall=0.75、mrr=0.542;B01 生成失败 → 忠实度分母只剩 3 题(0.667),skipped=2。"""
    async def fake_search(strategy, case, **kwargs):
        assert strategy == "hybrid_rerank"          # 趋势只跑生产策略
        return HITS.get(case["id"])

    monkeypatch.setattr(rag_eval, "_search", fake_search)
    deps = _deps(llm=_FakeLLM(fail={"问题三"}),
                 judge=_FakeJudge({"问题一": "faithful", "问题二": "hallucination",
                                   "问题五": "faithful"}))

    out = await rag_eval.run_trend(None, deps=deps)

    assert out["recall_at_k"] == pytest.approx(0.75)
    assert out["mrr"] == pytest.approx(0.542)       # 0.541667 → _round 三位(与 ch04 产物同精度)
    assert out["faithfulness"] == pytest.approx(0.667)   # 2/3 → _round 三位
    assert out["dataset_size"] == 4                 # 五道可答题里 C01 检索未评上
    assert out["skipped"] == 2                      # C01 检索失败 + B01 生成失败

    detail = out["detail"]
    assert set(detail) == {"A_policy", "B_model", "C_colloquial", "E_multi"}   # D 桶不参
    assert detail["A_policy"] == {"recall_at_k": 0.5, "mrr": 0.5,
                                  "faithfulness": 0.5, "n": 2}
    assert detail["B_model"] == {"recall_at_k": 1.0, "mrr": 0.5,
                                 "faithfulness": None, "n": 1}
    assert detail["C_colloquial"] == {"recall_at_k": None, "mrr": None,
                                      "faithfulness": None, "n": 0}
    assert detail["E_multi"] == {"recall_at_k": 1.0, "mrr": 0.667,
                                 "faithfulness": 1.0, "n": 1}


async def test_run_trend_raises_when_all_generations_fail(monkeypatch):
    """检索全 None + 生成全失败 → 一条可评分样本都没有:RuntimeError,不落一片 0.00。"""
    async def fake_search(strategy, case, **kwargs):
        return None

    monkeypatch.setattr(rag_eval, "_search", fake_search)
    deps = _deps(llm=_FakeLLM(fail={"问题一", "问题二", "问题三", "问题四", "问题五"}),
                 judge=_FakeJudge({}))

    with pytest.raises(RuntimeError, match="趋势评估无可评分样本"):
        await rag_eval.run_trend(None, deps=deps)


async def test_run_trend_keeps_none_faithfulness_when_no_verdict(monkeypatch):
    """检索都在、生成全挂:检索指标照常给(有样本),忠实度无一份判定 → None 不落 0。"""
    async def fake_search(strategy, case, **kwargs):
        return HITS.get(case["id"])

    monkeypatch.setattr(rag_eval, "_search", fake_search)
    deps = _deps(llm=_FakeLLM(fail={"问题一", "问题二", "问题三", "问题五"}),
                 judge=_FakeJudge({}))

    out = await rag_eval.run_trend(None, deps=deps)
    assert out["recall_at_k"] == pytest.approx(0.75)
    assert out["faithfulness"] is None
    assert out["skipped"] == 5                      # 检索未评上 1 + 生成失败 4
    assert out["dataset_size"] == 4


async def test_run_trend_raises_when_all_searches_empty(monkeypatch):
    """集合在但全空(rebuild 半途/索引未建):全 [] 不是 0 分质量信号 → RuntimeError。

    与「全 None(检索调用失败)」同一条守卫;生成段都不该发起(白花裁判钱)。
    """
    gen_calls: list[str] = []

    async def empty_search(strategy, case, **kwargs):
        return []

    class _CountingLLM(_FakeLLM):
        async def ainvoke(self, messages):
            gen_calls.append(messages[-1].content)
            return await super().ainvoke(messages)

    monkeypatch.setattr(rag_eval, "_search", empty_search)
    with pytest.raises(RuntimeError, match="趋势评估无可评分样本"):
        await rag_eval.run_trend(None, deps=_deps(llm=_CountingLLM(), judge=_FakeJudge({})))
    assert gen_calls == []                          # 空索引在生成前就拦下


async def test_run_trend_partial_empty_hits_are_real_metrics(monkeypatch):
    """部分题零命中、其余题有证据:正常出真指标(零命中题按 0 分参平均),不抛错。

    与「全空」的边界分开钉:只有**每一道**都空才是不可评分。
    """
    hits = {"A01": [_hit(1, "政策 > 退货")], "A02": [], "B01": [], "C01": [_hit(1, "口语 > 退")],
            "E01": [_hit(1, "运费承担 > 买家"), _hit(2, "换货运费 > 商家")]}

    async def fake_search(strategy, case, **kwargs):
        return hits[case["id"]]

    monkeypatch.setattr(rag_eval, "_search", fake_search)
    deps = _deps(llm=_FakeLLM(fail={"问题一", "问题二", "问题三", "问题四", "问题五"}),
                 judge=_FakeJudge({}))
    out = await rag_eval.run_trend(None, deps=deps)

    assert out["dataset_size"] == 5                 # 全检索都「评上了」(空结果也是真结果)
    assert out["recall_at_k"] == pytest.approx(0.6)  # A01 1 + A02 0 + B01 0 + C01 1 + E01 1
    assert out["faithfulness"] is None              # 生成全挂:忠实度不落 0


async def test_run_trend_isolates_errs(monkeypatch):
    """记账隔离(spec D16):调用方 `_errs` 既不被本轮消费,也不被本轮追加。

    同进程 eval-rag 的「全轮 N 次失败」不能把趋势轮的失败算进自己账上;模块列表也
    不跨轮无界增长。
    """
    async def fake_search(strategy, case, **kwargs):
        return HITS.get(case["id"])

    monkeypatch.setattr(rag_eval, "_search", fake_search)
    monkeypatch.setattr(rag_eval, "_errs", ["先前 eval-rag 的失败:retrieve:dense:A01"])
    caller_list = rag_eval._errs

    deps = _deps(llm=_FakeLLM(fail={"问题三"}),
                 judge=_FakeJudge({"问题一": "faithful", "问题二": "faithful",
                                   "问题五": "faithful"}))
    await rag_eval.run_trend(None, deps=deps)

    assert rag_eval._errs is caller_list            # 原列表对象原样放回
    assert rag_eval._errs == ["先前 eval-rag 的失败:retrieve:dense:A01"]   # 未追加本轮失败


# ── 作业层:run_eval_trend 落表 ──


class _Ctx:
    async def __aenter__(self):
        return object()

    async def __aexit__(self, *exc):
        return False


def _factory():
    """session_factory 形态:可调用,返回异步上下文管理器(不起真库)。"""
    return _Ctx()


async def test_run_eval_trend_inserts_row(monkeypatch):
    """run_trend 结果原样落 eval_runs(dataset_size + 四键 metrics),返回 id + 摘要。"""
    trend = {"recall_at_k": 0.75, "mrr": 0.5, "faithfulness": 0.6,
             "detail": {"A_policy": {"recall_at_k": 1.0, "mrr": 1.0,
                                     "faithfulness": 1.0, "n": 2}},
             "dataset_size": 4, "skipped": 1}
    calls: list[dict] = []

    async def fake_run_trend(session_factory, **kwargs):
        return trend

    class FakeRepo:
        def __init__(self, session):
            pass

        async def insert(self, *, triggered_by, dataset_size, metrics):
            calls.append({"triggered_by": triggered_by, "dataset_size": dataset_size,
                          "metrics": metrics})
            return 7

    monkeypatch.setattr(eval_trend_mod, "run_trend", fake_run_trend)
    monkeypatch.setattr(eval_trend_mod, "EvalRunRepo", FakeRepo)

    out = await run_eval_trend(_factory, SimpleNamespace(llm_model="m", judge_model=""),
                               triggered_by="手动")
    assert out == {"id": 7, "recall_at_k": 0.75, "mrr": 0.5, "faithfulness": 0.6,
                   "detail": trend["detail"]}
    assert calls == [{
        "triggered_by": "手动", "dataset_size": 4,
        "metrics": {"recall_at_k": 0.75, "mrr": 0.5, "faithfulness": 0.6,
                    "detail": trend["detail"]},
    }]


async def test_run_eval_trend_rejects_unknown_trigger(monkeypatch):
    """triggered_by 只认「手动」「定时」(ENUM 列);其他值在跑评估之前就 ValueError。"""
    async def boom(*args, **kwargs):
        raise AssertionError("非法 trigger 不应开始评估")

    monkeypatch.setattr(eval_trend_mod, "run_trend", boom)
    with pytest.raises(ValueError, match="手动"):
        await run_eval_trend(_factory, SimpleNamespace(llm_model="m", judge_model=""),
                             triggered_by="自动")


# ── API:轮次列表 delta / declining ──


class _FakeRepo:
    rows: list = []
    limits: list[int] = []

    def __init__(self, session):
        pass

    async def list_recent(self, limit=20):
        _FakeRepo.limits.append(limit)
        return list(_FakeRepo.rows)[:limit]


def _api_client(monkeypatch, rows: list) -> httpx.AsyncClient:
    _FakeRepo.rows, _FakeRepo.limits = rows, []
    monkeypatch.setattr(routes_review, "EvalRunRepo", _FakeRepo)
    app = FastAPI()
    app.include_router(create_review_router(_factory, Settings(
        _env_file=None, llm_base_url="https://x", llm_api_key="k", llm_model="m")))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


def _row(run_id: int, metrics: dict, *, triggered_by="定时") -> SimpleNamespace:
    return SimpleNamespace(id=run_id, triggered_by=triggered_by, dataset_size=50,
                           metrics=metrics, created_at=datetime(2026, 11, 12, 6, 0, 0))


async def test_eval_runs_api_delta_and_declining(monkeypatch):
    """两轮:MRR 下滑 → 最新一条 delta 为负、declining 含 mrr;最旧一条 delta 为空。"""
    detail = {"A_policy": {"recall_at_k": 1.0, "mrr": 1.0, "faithfulness": 1.0, "n": 10}}
    rows = [
        _row(2, {"recall_at_k": 0.8, "mrr": 0.5, "faithfulness": None, "detail": detail}),
        _row(1, {"recall_at_k": 0.7, "mrr": 0.6, "faithfulness": 0.9, "detail": detail},
             triggered_by="手动"),
    ]
    async with _api_client(monkeypatch, rows) as http:
        body = (await http.get("/api/review/eval-runs")).json()

    items = body["items"]
    assert [i["id"] for i in items] == [2, 1]                 # 最新在前
    assert (items[0]["triggered_by"], items[0]["dataset_size"]) == ("定时", 50)
    assert items[0]["metrics"] == rows[0].metrics             # 指标原样透传
    assert items[0]["created_at"] == "2026-11-12T06:00:00"
    assert items[0]["delta"] == {"recall_at_k": pytest.approx(0.1),
                                 "mrr": pytest.approx(-0.1)}  # None 指标不参与比较
    assert items[0]["declining"] == ["mrr"]
    assert items[1]["delta"] == {} and items[1]["declining"] == []
    assert _FakeRepo.limits == [20]                           # 缺省 20


async def test_eval_runs_api_empty_and_limit_clamped(monkeypatch):
    """空表 → {"items": []};limit 夹紧 1..50(负数不落到 SQL LIMIT)。"""
    async with _api_client(monkeypatch, []) as http:
        assert (await http.get("/api/review/eval-runs")).json() == {"items": []}
        assert (await http.get("/api/review/eval-runs", params={"limit": 0})).status_code == 200
        assert (await http.get("/api/review/eval-runs", params={"limit": 999})).status_code == 200
    assert _FakeRepo.limits == [20, 1, 50]


@pytest.mark.integration
async def test_eval_runs_end_to_end_with_real_table(monkeypatch, session_factory):
    """真 MySQL 全链:run_eval_trend 落两轮 → GET /api/review/eval-runs 最新在前、
    第二轮 delta 相对第一轮、mrr 下滑进 declining(detail 经 JSON 列原样往返)。"""
    async with session_factory() as s:
        await s.execute(text("DELETE FROM eval_runs"))
        await s.commit()

    trends = iter([
        {"recall_at_k": 0.7, "mrr": 0.6, "faithfulness": 0.9,
         "detail": {"A_policy": {"recall_at_k": 1.0, "mrr": 1.0, "faithfulness": 1.0, "n": 2}},
         "dataset_size": 4, "skipped": 1},
        {"recall_at_k": 0.8, "mrr": 0.5, "faithfulness": 0.9,
         "detail": {"A_policy": {"recall_at_k": 1.0, "mrr": 0.5, "faithfulness": 1.0, "n": 2}},
         "dataset_size": 4, "skipped": 0},
    ])
    newest_detail = {"A_policy": {"recall_at_k": 1.0, "mrr": 0.5, "faithfulness": 1.0, "n": 2}}

    async def fake_run_trend(factory):
        return next(trends)

    monkeypatch.setattr(eval_trend_mod, "run_trend", fake_run_trend)
    settings = SimpleNamespace(llm_model="m", judge_model="")
    first = await run_eval_trend(session_factory, settings, triggered_by="定时")
    second = await run_eval_trend(session_factory, settings, triggered_by="手动")
    assert second["id"] > first["id"]                # 自增不随 DELETE 复位:只钉相对序
    ids = [second["id"], first["id"]]

    app = FastAPI()
    app.include_router(create_review_router(session_factory, Settings(
        _env_file=None, llm_base_url="https://x", llm_api_key="k", llm_model="m")))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as http:
        items = (await http.get("/api/review/eval-runs")).json()["items"]

    assert [i["id"] for i in items] == ids
    assert [i["triggered_by"] for i in items] == ["手动", "定时"]     # ENUM 中文值往返
    assert items[0]["metrics"]["detail"] == newest_detail     # JSON 列原样往返
    assert items[0]["delta"] == {"recall_at_k": pytest.approx(0.1),
                                 "mrr": pytest.approx(-0.1),
                                 "faithfulness": pytest.approx(0.0)}   # 持平也出 delta
    assert items[0]["declining"] == ["mrr"]
    assert items[1]["delta"] == {} and items[1]["declining"] == []


# ── 定时器:循环语义(忙跳过 INFO / 其他 WARNING / 间隔小时) ──


class _TimerRunner:
    def __init__(self, behaviors: list) -> None:
        self._behaviors = list(behaviors)
        self.starts: list[str] = []
        self.params: list[dict | None] = []

    async def start(self, name, params=None):
        self.starts.append(name)
        self.params.append(params)
        behavior = self._behaviors.pop(0)
        if isinstance(behavior, Exception):
            raise behavior
        return "job-1"


async def test_eval_trend_timer_sleeps_then_starts_and_tolerates_errors(monkeypatch, caplog):
    """先睡再触发:JobBusyError 只 INFO,其他异常 WARNING,循环不退出;取消即停。"""
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 4:                         # 第三次触发后模拟 lifespan 关停
            raise asyncio.CancelledError

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    runner = _TimerRunner([JobBusyError("已有作业在跑"), RuntimeError("boom"), None])
    caplog.set_level(logging.INFO, logger=eval_trend_mod.__name__)

    with pytest.raises(asyncio.CancelledError):
        await run_eval_trend_timer(runner, 2.0)

    assert sleeps == [7200.0, 7200.0, 7200.0, 7200.0]   # 小时 → 秒
    assert runner.starts == ["eval-trend"] * 3
    # ENUM 逐字:定时器每轮都必须带 triggered_by=定时(缺省会落成「手动」,趋势图读错来源)
    assert runner.params == [{"triggered_by": "定时"}] * 3
    levels = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert any(lv == "INFO" and "eval-trend" in msg for lv, msg in levels)
    assert any(lv == "WARNING" and "RuntimeError" in msg for lv, msg in levels)


async def test_registry_eval_trend_closure_passes_trigger(monkeypatch):
    """注册表闭包:triggered_by 透传(缺省「手动」),session_factory/settings 原样给作业。"""
    from app.core.jobs import build_default_registry

    seen: list[dict] = []

    async def fake_run_eval_trend(session_factory, settings, *, triggered_by):
        seen.append({"session_factory": session_factory, "settings": settings,
                     "triggered_by": triggered_by})
        return {"id": 1}

    monkeypatch.setattr("app.core.jobs.run_eval_trend", fake_run_eval_trend)
    factory, settings = _factory, SimpleNamespace(eval_interval_hours=0.0)
    registry = build_default_registry(factory, settings)

    assert await registry["eval-trend"]({}) is not None       # 手动作业:params 空
    await registry["eval-trend"]({"triggered_by": "定时"})
    assert [s["triggered_by"] for s in seen] == ["手动", "定时"]
    assert all(s["session_factory"] is factory and s["settings"] is settings for s in seen)


# ── 装配:定时器仅生产形态 + 间隔 > 0 才起,lifespan 关停取消 ──


def test_eval_interval_hours_defaults_off():
    """定时器默认关(0.0):不显式配置就不建后台任务;显式值原样进 Settings。"""
    assert _prod_settings().eval_interval_hours == 0.0
    assert _prod_settings(eval_interval_hours=4.5).eval_interval_hours == 4.5


def _prod_settings(**overrides):
    return Settings(_env_file=None, llm_base_url="https://x", llm_api_key="k",
                    llm_model="m", **overrides)


def _hermetic_engine(monkeypatch):
    """生产形态装配不真连 MySQL:engine 探活走假连接,装配其余部分照旧(零外呼)。"""
    class _Conn:
        async def execute(self, *args, **kwargs):
            return object()

    class _ConnCtx:
        async def __aenter__(self):
            return _Conn()

        async def __aexit__(self, *exc):
            return False

    class _Engine:
        def connect(self):
            return _ConnCtx()

        async def dispose(self):
            return None

    monkeypatch.setattr("app.main.create_db_engine", lambda settings: _Engine())
    monkeypatch.setattr("app.main.create_session_factory", lambda engine: _factory)


async def test_lifespan_starts_and_cancels_eval_timer(monkeypatch):
    """生产形态 + 间隔 > 0:启动起任务挂 app.state.eval_timer,关停取消(不拦退出)。"""
    from app.main import create_app

    _hermetic_engine(monkeypatch)
    started: list[tuple] = []

    async def fake_timer(job_runner, hours):
        started.append((job_runner, hours))
        await asyncio.sleep(3600)                    # 永不自然返回:只能被关停取消

    monkeypatch.setattr("app.main.run_eval_trend_timer", fake_timer)
    app = create_app(_prod_settings(eval_interval_hours=6),
                     chat_model=ScriptedChatModel(pieces=["ok"]))
    async with app.router.lifespan_context(app):
        timer = app.state.eval_timer
        assert timer is not None and not timer.done()
        await asyncio.sleep(0)                       # 让任务跑到首个 await,再断言入参
        assert started and started[0][1] == 6.0      # 间隔原样传给循环
        assert started[0][0] is app.state.jobs        # 全局串行 JobRunner(生产注册表)
    assert timer.cancelled()                         # 关停已取消


async def test_lifespan_no_eval_timer_by_default_or_inmemory(monkeypatch):
    """默认 0 = 关;InMemory 形态即使配了间隔也不起(定时器只在生产装配)。"""
    from app.main import create_app

    _hermetic_engine(monkeypatch)
    calls: list = []

    async def fake_timer(job_runner, hours):
        calls.append(hours)

    monkeypatch.setattr("app.main.run_eval_trend_timer", fake_timer)
    inmem = create_app(_prod_settings(eval_interval_hours=3),
                       chat_model=ScriptedChatModel(pieces=["ok"]),
                       store=InMemorySessionStore())
    prod_default = create_app(_prod_settings(), chat_model=ScriptedChatModel(pieces=["ok"]))
    for app in (inmem, prod_default):
        async with app.router.lifespan_context(app):
            assert getattr(app.state, "eval_timer", None) is None
    assert calls == []
