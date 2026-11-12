# app/services/intent_cost.py
"""ch09 T13 意图成本:按 `intent:` 标签把 token 花销分堆(纯聚合 + Metrics 查询)。

真机口径(自部署 Langfuse 4.78,events-only,已实测):`/api/public/traces` 与
`/api/public/observations` 不可用,只能用 Metrics API;`view=traces` 直接 400。
更关键的一条:**tags 只落在** `intent-tagged` 那条零成本 EVENT 行,**token 在同 trace
的其他 observation 行**——单条 `dimensions=[tags, traceId]` 查询里带 tag 的行
`sum_totalTokens` 恒 0,照 brief 原样一条查询加总会得到「每意图 0 token」的假账。
故分两条查询再按 traceId join:

1. tags 维度:`(tags, traceId)` 明细 → 意图 ↔ traceId 归属;
2. traceId 维度:`SUM(totalTokens)` / `SUM(totalCost)` → 每条 trace 的总量。

一行 tags 明细的 tokens 一律丢弃(它只用来建归属),token/cost 只取第 2 条查询,
同 trace 的重复行不会重复计费。服务端负责:剥 `intent:` 前缀、无 intent tag 的行忽略、
`count` = 该意图下 DISTINCT traceId 数、cost 原样汇总(None 安全,**不按单价自算**)。

两条查询都必须带 `fromTimestamp/toTimestamp`(ISO 8601),且因维度含高基数字段
traceId,必须同时给 `config.row_limit` 与按 measure 的 `orderBy desc`——缺任一条
服务端 400(实测)。端点优先级:`api.metrics.metrics`(v2)→ 4xx/AttributeError
回落 `api.legacy.metrics_v1.metrics`(同仓库参考实现实测路径);5xx 不回落,直接抛。

`aggregate_intent_rows` 是纯函数:输入行可来自任一端点,`tags` 归一成 list
(偶发裸字符串),数值容忍 None/字符串;排序 tokens 降序、同额按意图名升序,
输出确定性。
"""
import asyncio
import json
import logging
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)

INTENT_TAG_PREFIX = "intent:"
ROW_LIMIT = 1000            # 与真机实测值一致;两个维度都要它才不被 400


def _as_list(tags) -> list:
    """tags 归一:None → [],裸字符串 → [字符串],其余原样(list 或其它可迭代)。"""
    if tags is None:
        return []
    if isinstance(tags, str):
        return [tags]
    return list(tags)


def _num(value) -> float | None:
    """行内数值容忍 None/数字字符串;非法 → None(不做价格换算)。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def aggregate_intent_rows(rows: list[dict]) -> list[dict]:
    """按 intent 聚成 `[{intent, tokens, count, cost}]`,tokens 降序(同额按意图名)。

    rows 须已带 intent 归属(即 tags 查询那些行):无 `intent:` tag 的行忽略;
    tokens 是行内 `sum_totalTokens` 相加;count 是该意图下 DISTINCT traceId 数;
    cost 把非 None 的 `sum_totalCost` 相加,全缺 → None(不按单价自算)。
    """
    acc: dict[str, dict] = {}
    for row in rows:
        intents = [str(t)[len(INTENT_TAG_PREFIX):] for t in _as_list(row.get("tags"))
                   if str(t).startswith(INTENT_TAG_PREFIX)]
        if not intents:
            continue
        intent = intents[0]
        entry = acc.setdefault(intent, {"tokens": 0.0, "traces": set(), "cost": None})
        tokens = _num(row.get("sum_totalTokens"))
        if tokens is not None:
            entry["tokens"] += tokens
        cost = _num(row.get("sum_totalCost"))
        if cost is not None:
            entry["cost"] = cost + (entry["cost"] or 0.0)
        trace_id = row.get("traceId")
        if trace_id is not None:
            entry["traces"].add(trace_id)

    items = [{"intent": intent, "tokens": int(entry["tokens"]),
              "count": len(entry["traces"]), "cost": entry["cost"]}
             for intent, entry in acc.items()]
    items.sort(key=lambda r: (-r["tokens"], r["intent"]))
    return items


def _window(days: int) -> tuple[str, str]:
    """近 days 天窗口(到此刻),ISO 8601 秒级 Z——真机要求两条时间戳都在。"""
    now = datetime.now(timezone.utc)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return (now - timedelta(days=days)).strftime(fmt), now.strftime(fmt)


def _query_rows(v2: Callable | None, legacy: Callable | None, query: dict) -> list[dict]:
    """两条端点按序试:v2 成功即返回;4xx/AttributeError → legacy 重试同一 query。

    v2 为 None(SDK 无该端点)直接走 legacy;两者皆无 → RuntimeError。5xx 与其他
    异常不回落(端点版本问题与上游故障要分开),直接抛出由调用方处理。
    """
    payload = json.dumps(query, ensure_ascii=False)
    if v2 is not None:
        try:
            return _rows_of(v2(query=payload))
        except AttributeError:
            pass                                  # SDK 版本怪相:端点属性存在但不可调
        except Exception as exc:  # noqa: BLE001 —— 只有 4xx 视作端点不可用
            status = getattr(exc, "status_code", None)
            if not (isinstance(status, int) and 400 <= status < 500):
                raise
            logger.info("[intent_cost] v2 metrics 端点不可用(status=%s),回落 legacy", status)
    if legacy is None:
        raise RuntimeError("Langfuse Metrics API 不可用(v2 失败且无 legacy 端点)")
    return _rows_of(legacy(query=payload))


def _rows_of(resp) -> list[dict]:
    """响应统一成 list[dict]:SDK 返回 pydantic 模型(data 为 dict 列表)。"""
    data = getattr(resp, "data", None)
    if data is None and isinstance(resp, dict):
        data = resp.get("data")
    return [dict(row) if not isinstance(row, dict) else row for row in (data or [])]


def _build_query(dimensions: list[dict], frm: str, to: str, *,
                 with_cost: bool = False) -> dict:
    """真机跑通的查询形状:dimensions + 必填时间戳 + orderBy/row_limit(高基数维度硬要求)。"""
    metrics = [{"measure": "totalTokens", "aggregation": "sum"}]
    if with_cost:
        metrics.append({"measure": "totalCost", "aggregation": "sum"})
    return {
        "view": "observations",
        "metrics": metrics,
        "dimensions": dimensions,
        "filters": [],
        "fromTimestamp": frm,
        "toTimestamp": to,
        "orderBy": [{"field": "sum_totalTokens", "direction": "desc"}],
        "config": {"row_limit": ROW_LIMIT},
    }


def _metrics_endpoint(client) -> tuple[Callable | None, Callable | None]:
    """返回 `(v2|None, legacy|None)` 两个 callable;属性缺失记 None(探测在调用时)。

    SDK 的 disabled client(无 key 时被禁用)连 `api` 属性都没有,故整条 getattr
    链都要设默认值——缺端点不是异常,交给 `_query_rows` 统一报不可用。
    """
    api = getattr(client, "api", None)
    v2 = getattr(getattr(api, "metrics", None), "metrics", None)
    legacy = getattr(getattr(getattr(api, "legacy", None), "metrics_v1", None), "metrics", None)
    return v2, legacy


async def fetch_intent_cost(client, days: int = 7) -> list[dict]:
    """拉近 days 天按意图的 token 账:`[{intent, tokens, count, cost}]`,tokens 降序。

    两条 Metrics 查询按 traceId join(原因见模块 docstring)。同步 SDK 调用经
    `asyncio.to_thread` 放线程池——真机单次查询百毫秒级,不能堵事件循环。
    """
    v2, legacy = _metrics_endpoint(client)
    frm, to = _window(days)
    tag_rows = await asyncio.to_thread(
        _query_rows, v2, legacy, _build_query([{"field": "tags"}, {"field": "traceId"}], frm, to))
    total_rows = await asyncio.to_thread(
        _query_rows, v2, legacy,
        _build_query([{"field": "traceId"}], frm, to, with_cost=True))

    totals = {row.get("traceId"): row for row in total_rows if row.get("traceId")}
    joined = []
    for row in tag_rows:
        intent_tags = [t for t in _as_list(row.get("tags"))
                       if str(t).startswith(INTENT_TAG_PREFIX)]
        if not intent_tags:
            continue                                  # 无意图归属的明细行不参与
        total = totals.get(row.get("traceId"), {})
        joined.append({
            "tags": intent_tags,
            "traceId": row.get("traceId"),
            "sum_totalTokens": total.get("sum_totalTokens"),
            "sum_totalCost": total.get("sum_totalCost"),
        })
    return aggregate_intent_rows(joined)
