# tests/test_intent_cost.py
"""ch09 T13 意图成本:纯聚合 + Metrics 查询(v2→legacy 回落)+ /api/review/intent-cost。

全部 hermetic——fake Langfuse client,不连服务、不 import 真 langfuse。真机证据
(4.78 上按意图列出非零 token)在 Task 13 Step 5 冒烟,不在这份单测。

fake 端点按查询维度分派:带 tags 维度 → 意图映射行;只带 traceId → 每条 trace 的
token/cost 汇总行。这复刻真机口径——tags 只落在 intent-tagged 那条零成本 EVENT 行,
token 在同 trace 的其他 observation 行,单条查询拿不到「意图 × token」。
"""
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from app.api.routes_review import create_review_router
from app.core.config import Settings
from app.services.intent_cost import aggregate_intent_rows, fetch_intent_cost


def _settings(**over) -> Settings:
    kw = {
        "_env_file": None,  # 屏蔽 .env:单测封闭(先例:tests/test_observability.py)
        "llm_base_url": "https://api.test/v1",
        "llm_api_key": "sk-test",
        "llm_model": "test-model",
    }
    kw.update(over)
    return Settings(**kw)


class _Endpoint:
    """假 metrics 端点(可调用):记录每次查询 JSON,返回 handler 的行(异常原样抛)。"""

    def __init__(self, handler):
        self.handler = handler
        self.queries: list[dict] = []

    def __call__(self, *, query: str):
        q = json.loads(query)
        self.queries.append(q)
        return SimpleNamespace(data=self.handler(q))


def _dims(query: dict) -> list[str]:
    return [d["field"] for d in query["dimensions"]]


def _default_handler(tag_rows, total_rows):
    return lambda q: tag_rows if "tags" in _dims(q) else total_rows


def _client(*, tag_rows=None, total_rows=None, v2=None, legacy=None):
    """fake Langfuse client:api.metrics.metrics 优先;legacy 只在显式给出时挂上。"""
    api = SimpleNamespace()
    api.metrics = SimpleNamespace(
        metrics=v2 if v2 is not None else _Endpoint(_default_handler(tag_rows, total_rows)))
    if legacy is not None:
        api.legacy = SimpleNamespace(metrics_v1=SimpleNamespace(metrics=legacy))
    return SimpleNamespace(api=api)


def _review_client(intent_cost_client, settings: Settings | None = None) -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(create_review_router(
        lambda: None,
        settings or _settings(langfuse_public_key="pk", langfuse_secret_key="sk"),
        intent_cost_client=intent_cost_client))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


# ── 纯聚合 ────────────────────────────────────────────────────────────────


def test_aggregate_sums_tokens_and_dedups_traces():
    """同 trace 多行 → tokens 照加、count 只算 1;按 tokens 降序。"""
    rows = [
        {"tags": ["intent:退款退货"], "traceId": "t1", "sum_totalTokens": 100},
        {"tags": ["intent:退款退货"], "traceId": "t1", "sum_totalTokens": 50},
        {"tags": ["intent:物流"], "traceId": "t2", "sum_totalTokens": 300},
    ]
    assert aggregate_intent_rows(rows) == [
        {"intent": "物流", "tokens": 300, "count": 1, "cost": None},
        {"intent": "退款退货", "tokens": 150, "count": 1, "cost": None},
    ]


def test_aggregate_ignores_rows_without_intent_tag():
    """无 intent tag / 空 tags / tags 为 None 的行一律不计入。"""
    rows = [
        {"tags": [], "traceId": "t1", "sum_totalTokens": 1455},
        {"tags": ["channel:web"], "traceId": "t1", "sum_totalTokens": 10},
        {"tags": None, "traceId": "t2", "sum_totalTokens": 5},
        {"tags": ["intent:物流"], "traceId": "t3", "sum_totalTokens": 7},
    ]
    assert aggregate_intent_rows(rows) == [
        {"intent": "物流", "tokens": 7, "count": 1, "cost": None},
    ]


def test_aggregate_accepts_bare_string_tags():
    """tags 偶发是裸字符串(非列表),归一后照常识别。"""
    rows = [{"tags": "intent:售后", "traceId": "t1", "sum_totalTokens": 9}]
    assert aggregate_intent_rows(rows) == [
        {"intent": "售后", "tokens": 9, "count": 1, "cost": None},
    ]


def test_aggregate_cost_none_safe_and_summed():
    """cost 缺失行不挡路:该意图全无 cost → None;有则把非 None 值相加。"""
    rows = [
        {"tags": ["intent:A"], "traceId": "t1", "sum_totalTokens": 3, "sum_totalCost": 0.5},
        {"tags": ["intent:A"], "traceId": "t2", "sum_totalTokens": 4, "sum_totalCost": None},
        {"tags": ["intent:B"], "traceId": "t3", "sum_totalTokens": 5},
    ]
    assert aggregate_intent_rows(rows) == [
        {"intent": "A", "tokens": 7, "count": 2, "cost": 0.5},
        {"intent": "B", "tokens": 5, "count": 1, "cost": None},
    ]


def test_aggregate_ties_sorted_by_intent():
    """tokens 相同按意图名升序,输出确定性。"""
    rows = [
        {"tags": ["intent:退款退货"], "traceId": "t1", "sum_totalTokens": 10},
        {"tags": ["intent:物流"], "traceId": "t2", "sum_totalTokens": 10},
    ]
    assert [r["intent"] for r in aggregate_intent_rows(rows)] == ["物流", "退款退货"]


# ── fetch:查询形状与 join ──────────────────────────────────────────────────


async def test_fetch_joins_trace_totals_and_query_shape():
    """tags 行的 tokens 为 0(真机口径),token 取自同 trace 的汇总行。"""
    tag_rows = [
        {"tags": ["intent:退款退货"], "traceId": "t1", "sum_totalTokens": 0},
        {"tags": [], "traceId": "t1", "sum_totalTokens": 1455},
    ]
    total_rows = [{"traceId": "t1", "sum_totalTokens": 1455, "sum_totalCost": 0}]
    v2 = _Endpoint(_default_handler(tag_rows, total_rows))

    items = await fetch_intent_cost(_client(v2=v2), days=1)

    assert items == [{"intent": "退款退货", "tokens": 1455, "count": 1, "cost": 0.0}]
    tag_q, total_q = v2.queries
    assert _dims(tag_q) == ["tags", "traceId"]
    assert _dims(total_q) == ["traceId"]
    for q in v2.queries:
        assert q["view"] == "observations"
        assert q["filters"] == []
        assert q["fromTimestamp"].endswith("Z") and q["toTimestamp"].endswith("Z")
        assert q["orderBy"] == [{"field": "sum_totalTokens", "direction": "desc"}]
        assert q["config"]["row_limit"] == 1000
    assert total_q["metrics"] == [
        {"measure": "totalTokens", "aggregation": "sum"},
        {"measure": "totalCost", "aggregation": "sum"},
    ]


class _HttpError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"http {status_code}")
        self.status_code = status_code


@pytest.mark.parametrize("boom", [
    _HttpError(400), _HttpError(404), AttributeError("no such endpoint"),
])
async def test_fetch_falls_back_to_legacy(boom):
    """v2 端点 4xx / AttributeError → 回落 legacy,两条查询照同一形状走。"""
    def v2(_query):
        raise boom

    tag_rows = [{"tags": ["intent:退款退货"], "traceId": "t1", "sum_totalTokens": 0}]
    total_rows = [{"traceId": "t1", "sum_totalTokens": 1455, "sum_totalCost": 0}]
    legacy = _Endpoint(_default_handler(tag_rows, total_rows))

    items = await fetch_intent_cost(
        _client(v2=_Endpoint(v2), legacy=legacy), days=1)

    assert items == [{"intent": "退款退货", "tokens": 1455, "count": 1, "cost": 0.0}]
    assert len(legacy.queries) == 2


async def test_fetch_does_not_fall_back_on_5xx():
    """5xx 不是端点版本问题,直接抛(接口层再转 503)。"""
    def v2(_query):
        raise _HttpError(500)

    legacy = _Endpoint(lambda q: [])
    with pytest.raises(_HttpError):
        await fetch_intent_cost(_client(v2=_Endpoint(v2), legacy=legacy), days=1)
    assert legacy.queries == []


async def test_fetch_raises_clear_error_when_no_metrics_endpoint():
    """SDK 的 disabled client 连 .api 都没有:报「不可用」而不是 AttributeError 裸奔。"""
    with pytest.raises(RuntimeError, match="Metrics API 不可用"):
        await fetch_intent_cost(SimpleNamespace(), days=1)


# ── 接口 ──────────────────────────────────────────────────────────────────


async def test_endpoint_503_when_langfuse_disabled(monkeypatch):
    """未配置三键 → 503;且根本不构造 client(真 langfuse.get_client 调用即炸)。"""
    import langfuse

    def _boom(*a, **kw):
        raise AssertionError("未配置时不该构造 Langfuse client")

    monkeypatch.setattr(langfuse, "get_client", _boom)
    async with _review_client(None, settings=_settings()) as http:
        resp = await http.get("/api/review/intent-cost")
    assert resp.status_code == 503
    assert "Langfuse" in resp.json()["detail"]


async def test_endpoint_returns_sorted_rows_with_fake_client():
    """7 天窗口:两条 trace 归到两个意图,按 tokens 降序,configured=true。"""
    tag_rows = [
        {"tags": ["intent:退款退货"], "traceId": "t1", "sum_totalTokens": 0},
        {"tags": ["intent:物流"], "traceId": "t2", "sum_totalTokens": 0},
        {"tags": [], "traceId": "t1", "sum_totalTokens": 300},
    ]
    total_rows = [
        {"traceId": "t1", "sum_totalTokens": 300, "sum_totalCost": None},
        {"traceId": "t2", "sum_totalTokens": 900, "sum_totalCost": None},
    ]
    v2 = _Endpoint(_default_handler(tag_rows, total_rows))

    async with _review_client(_client(v2=v2)) as http:
        body = (await http.get("/api/review/intent-cost")).json()

    assert body == {
        "days": 7,
        "items": [
            {"intent": "物流", "tokens": 900, "count": 1, "cost": None},
            {"intent": "退款退货", "tokens": 300, "count": 1, "cost": None},
        ],
        "configured": True,
    }
    assert len(v2.queries) == 2


async def test_endpoint_clamps_days():
    """days 夹紧 1..30,响应回显夹紧后的值。"""
    v2 = _Endpoint(lambda q: [])
    async with _review_client(_client(v2=v2)) as http:
        assert (await http.get("/api/review/intent-cost", params={"days": 0})).json()["days"] == 1
        assert (await http.get("/api/review/intent-cost",
                               params={"days": 999})).json()["days"] == 30


async def test_endpoint_503_when_query_fails():
    """已配置但 Langfuse 不可达/报错 → 503(观测是旁路,接口给出可读提示)。"""
    def v2(_query):
        raise RuntimeError("langfuse down")

    async with _review_client(_client(v2=_Endpoint(v2))) as http:
        resp = await http.get("/api/review/intent-cost")
    assert resp.status_code == 503
    assert "查询失败" in resp.json()["detail"]


async def test_endpoint_503_when_client_construction_fails(monkeypatch):
    """M-b:get_client() 在 try 外会让构造失败裸奔成 500;已配置但构造失败同样按文档 503。"""
    import langfuse

    def _boom(*a, **kw):
        raise RuntimeError("sdk misconfigured")

    monkeypatch.setattr(langfuse, "get_client", _boom)
    async with _review_client(None, settings=_settings(
            langfuse_public_key="pk", langfuse_secret_key="sk",
            langfuse_base_url="http://lf")) as http:
        resp = await http.get("/api/review/intent-cost")
    assert resp.status_code == 503
    assert "查询失败" in resp.json()["detail"]
