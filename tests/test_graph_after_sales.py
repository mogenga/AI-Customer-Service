# tests/test_graph_after_sales.py
"""售后确定性子流程节点单测:槽位判定 / 取单 / 订单卡片 interrupt / 取消出口 / 两条路由。

槽位规则(确定性,spec §3/§12;节点 docstring 同文):
  1. resolved_question 或 user_message 里出现 4-20 位数字(词边界,避免从更长数字串
     截前 20 位;日期/时间/金额形态排除)→ order + 该单号;
  2. 否则「售后动词(退/换/售后/维修/退款/退货)+ (指代词 这个/这件/这单/它/该订单/
     此单 或 行动短语)」→ order,单号取历史消息里最近出现的一个;历史里没有 →
     order + None(走订单卡片让用户选)。「它」带词边界(「其它」不误命中);行动短语
     须「我要/我想/帮我/申请」+ 售后动词紧邻(「我想退货」是 order,「我想咨询一下
     退货政策」「怎么申请退货」是 policy);
  3. 其余 → policy(纯政策问法走普通知识路,如「退货政策是什么」)。

pick_order 的 interrupt 用模块级间接 `_interrupt = interrupt`(monkeypatch
`after_sales_mod._interrupt` 注入 fake 只替身本模块,不污染 langgraph 本体);节点
**不接 writer 参数**——interrupt 前发任何事件都会在 resume 重跑时重放,订单卡片由
服务层从 updates 流的 __interrupt__ 翻译(全局约束),故这里用签名断言钉死零输出。

fetch_order 的 query_order 用 @tool 假件:成功/未知单号/抛错/缺工具/坏 JSON 五态,
一律不抛、只回 order_lookup_ok。
"""
import inspect
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

import app.graph.nodes.after_sales as after_sales_mod
from app.core.config import Settings
from app.graph.nodes.after_sales import (
    after_sales_cancel_reply,
    after_sales_pick_order,
    after_sales_slot,
    make_after_sales_fetch_order,
    route_after_pick,
    route_after_slot,
)
from app.graph.prompts import AFTER_SALES_CANCEL_REPLY
from app.graph.state import Toolkit
from app.tools import mock_data


def _settings(**over) -> Settings:
    kw = {
        "_env_file": None,  # 屏蔽 .env:单测封闭(先例:tests/test_graph_agent.py)
        "llm_base_url": "https://api.test/v1",
        "llm_api_key": "sk-test",
        "llm_model": "test-model",
        "tool_max_retries": 0,      # 抛错假件不重试,测试不白等
        "tool_retry_delay_seconds": 0,
    }
    kw.update(over)
    return Settings(**kw)


def _state(resolved: str, user: str | None = None, messages: list | None = None) -> dict:
    return {"resolved_question": resolved, "user_message": user or resolved,
            "messages": list(messages or [])}


def _config(toolkit: Toolkit | None = None) -> RunnableConfig:
    cfg = {"configurable": {}}
    if toolkit is not None:
        cfg["configurable"]["toolkit"] = toolkit
    return cfg


# ── 槽位 ──────────────────────────────────────────────────────────────────

async def test_slot_explicit_order_id():
    out = after_sales_slot(_state("订单 1001 能退吗"))
    assert out == {"after_sales_scope": "order", "order_id": "1001"}


async def test_slot_explicit_order_id_from_user_message_when_resolved_generic():
    # resolve 只把问法归一、没带出单号时,原话里的单号仍要接住
    out = after_sales_slot(_state("这个能退吗", "订单 1002 能退吗"))
    assert out == {"after_sales_scope": "order", "order_id": "1002"}


async def test_slot_explicit_id_beats_history():
    # 原话明确给了单号,就不能被历史里更早的单号覆盖
    history = [HumanMessage(content="订单 1002 到哪了"), AIMessage(content="运输中")]
    out = after_sales_slot(_state("订单 1003 能退吗", messages=history))
    assert out == {"after_sales_scope": "order", "order_id": "1003"}


async def test_slot_anaphora_takes_most_recent_history_order_id():
    history = [
        HumanMessage(content="订单 1001 到哪了"),
        AIMessage(content="已签收"),
        HumanMessage(content="那订单 1002 呢"),
        AIMessage(content="运输中"),
    ]
    out = after_sales_slot(_state("这个能退吗", messages=history))
    assert out == {"after_sales_scope": "order", "order_id": "1002"}


async def test_slot_anaphora_without_history_order_id_still_order():
    # 指代 + 售后动词但历史无线索 → order + None(ctx 交给订单卡片)
    out = after_sales_slot(_state("它能退吗", messages=[AIMessage(content="好的")]))
    assert out == {"after_sales_scope": "order", "order_id": None}


async def test_slot_history_date_not_taken_as_order_id():
    """T8 评审 Important-1:历史里的 ISO 日期(2026-10-16 08:45)不能被当成单号;
    真实历史单号 1002 才是该取的线索。"""
    history = [
        HumanMessage(content="订单 1002 到哪了"),
        AIMessage(content="您的包裹已于 2026-10-16 08:45 签收"),
    ]
    out = after_sales_slot(_state("这个能退吗", messages=history))
    assert out == {"after_sales_scope": "order", "order_id": "1002"}


async def test_slot_history_only_date_yields_no_order_id():
    """历史只有日期/金额、没有订单号 → order + None(弹卡片),绝不拿日期片段当单号。"""
    history = [AIMessage(content="您的包裹已于 2026-10-16 08:45 签收,金额 ¥599.00")]
    out = after_sales_slot(_state("这个能退吗", messages=history))
    assert out == {"after_sales_scope": "order", "order_id": None}


@pytest.mark.parametrize("text", [
    "您的包裹已于 2026-10-16 08:45 签收",   # ISO 日期 + 时间
    "金额 ¥599.00,实付 599.00 元",          # 金额(货币符 + 小数)
    "2026/10/16 下的单",                    # 斜杠日期段里的 2026 仍是日期
    "2026年10月16日 下的单",                # 中文日期形态
])
async def test_slot_extraction_ignores_date_and_amount_forms(text):
    # 单号形态校验:排除后不应抽出任何 4-20 位数字段
    from app.graph.nodes.after_sales import _extract_order_id
    assert _extract_order_id(text) is None


async def test_slot_action_phrase_must_be_adjacent_to_after_sales_verb():
    """T8 评审 Important-2:「我想咨询一下退货政策」是问政策,不是对某单动手 → policy。"""
    out = after_sales_slot(_state("我想咨询一下退货政策"))
    assert out == {"after_sales_scope": "policy", "order_id": None}


async def test_slot_how_to_apply_is_policy():
    """「怎么申请退货」问的是流程 → policy,不能弹订单卡片。"""
    out = after_sales_slot(_state("怎么申请退货"))
    assert out == {"after_sales_scope": "policy", "order_id": None}


async def test_slot_other_order_is_policy_not_anaphora():
    """「其它」里的「它」不是指代词:无单号、无行动短语 → policy。"""
    out = after_sales_slot(_state("其他订单能退吗"))
    assert out == {"after_sales_scope": "policy", "order_id": None}


async def test_slot_ignores_numeric_runs_longer_than_20_digits():
    # 超长数字串不是订单号:不做前 20 位截取(4-20 位须是完整数字段);带「这单」→
    # order 但单号不取,交订单卡片
    out = after_sales_slot(_state("这单 123456789012345678901 能退吗"))
    assert out == {"after_sales_scope": "order", "order_id": None}


async def test_slot_pure_policy_question_is_policy():
    out = after_sales_slot(_state("退货政策是什么"))
    assert out == {"after_sales_scope": "policy", "order_id": None}


async def test_slot_action_phrase_without_id_is_order_related():
    # 「我想退货」是对某一单的行动意图(不是政策咨询)→ order + None → 弹卡片
    out = after_sales_slot(_state("我想退货"))
    assert out == {"after_sales_scope": "order", "order_id": None}


async def test_slot_after_sales_word_without_anaphora_or_action_is_policy():
    # 只有售后词、既无指代也无行动短语 → 按政策问法处理
    out = after_sales_slot(_state("退款要多久到账"))
    assert out == {"after_sales_scope": "policy", "order_id": None}


async def test_slot_anaphora_without_after_sales_word_is_policy():
    out = after_sales_slot(_state("这个耳机续航多久"))
    assert out == {"after_sales_scope": "policy", "order_id": None}


@pytest.mark.parametrize("scope, order_id, expected", [
    ("order", "1001", "after_sales_fetch_order"),
    ("order", None, "after_sales_pick_order"),
    ("policy", None, "retrieve_knowledge"),
])
def test_route_after_slot(scope, order_id, expected):
    assert route_after_slot({"after_sales_scope": scope, "order_id": order_id}) == expected


# ── 取单 ──────────────────────────────────────────────────────────────────

def _order_tool(payload: dict):
    @tool("query_order")
    async def fake_query_order(order_id: str) -> str:
        """查询订单(单测假件)。"""
        return json.dumps(payload, ensure_ascii=False)

    return fake_query_order


async def test_fetch_order_success():
    order = mock_data.random_order("1001")
    node = make_after_sales_fetch_order([_order_tool(order)], _settings())
    out = await node({"order_id": "1001"})
    assert out == {"order_data": order, "order_lookup_ok": True}


async def test_fetch_order_unknown_order_is_false():
    unknown = mock_data.random_order("9999")
    assert "error" in unknown
    node = make_after_sales_fetch_order([_order_tool(unknown)], _settings())
    out = await node({"order_id": "9999"})
    assert out == {"order_data": None, "order_lookup_ok": False}


async def test_fetch_order_tool_raises_is_false():
    @tool("query_order")
    async def boom(order_id: str) -> str:
        """查询订单(抛错假件)。"""
        raise RuntimeError("upstream down")

    node = make_after_sales_fetch_order([boom], _settings())
    out = await node({"order_id": "1001"})
    assert out == {"order_data": None, "order_lookup_ok": False}


async def test_fetch_order_missing_tool_is_false():
    node = make_after_sales_fetch_order([], _settings())
    out = await node({"order_id": "1001"})
    assert out == {"order_data": None, "order_lookup_ok": False}


async def test_fetch_order_bad_json_is_false():
    @tool("query_order")
    async def garbage(order_id: str) -> str:
        """查询订单(坏出参假件)。"""
        return "not-json"

    node = make_after_sales_fetch_order([garbage], _settings())
    out = await node({"order_id": "1001"})
    assert out == {"order_data": None, "order_lookup_ok": False}


async def test_fetch_order_missing_state_order_id_is_false():
    # 路由保证 pick 后才进来;防御分支:无单号不调工具、直接 False
    node = make_after_sales_fetch_order([_order_tool(mock_data.random_order("1001"))], _settings())
    out = await node({"order_id": None})
    assert out == {"order_data": None, "order_lookup_ok": False}


# ── 订单卡片 interrupt ────────────────────────────────────────────────────

def _patch_interrupt(monkeypatch, resume):
    calls: list = []

    def fake_interrupt(value):
        calls.append(value)
        return resume

    monkeypatch.setattr(after_sales_mod, "_interrupt", fake_interrupt)
    return calls


OPTIONS = [
    {"order_id": "1001", "title": "真无线降噪耳机", "status": "已签收",
     "amount": "¥599.00", "signed_at": "2026-10-15 14:30"},
    {"order_id": "1002", "title": "104键机械键盘", "status": "运输中",
     "amount": "¥658.00", "signed_at": None},
]


async def test_pick_order_interrupt_payload_from_toolkit(monkeypatch):
    calls = _patch_interrupt(monkeypatch, {"order_id": "1002"})
    toolkit = Toolkit(order_options=list(OPTIONS))
    out = after_sales_pick_order({"order_id": None}, _config(toolkit))

    assert calls == [{"type": "order_options", "items": OPTIONS}]
    assert out == {"order_id": "1002", "order_lookup_ok": None, "after_sales_cancelled": False}


async def test_pick_order_empty_options_and_int_order_id(monkeypatch):
    calls = _patch_interrupt(monkeypatch, {"order_id": 1001})
    out = after_sales_pick_order({"order_id": None}, _config(Toolkit(order_options=None)))

    assert calls == [{"type": "order_options", "items": []}]
    assert out["order_id"] == "1001"          # 数字单号归一成字符串(state 契约为 str)


async def test_pick_order_cancelled(monkeypatch):
    _patch_interrupt(monkeypatch, {"cancelled": True})
    out = after_sales_pick_order({"order_id": None}, _config(Toolkit(order_options=OPTIONS)))
    assert out == {"after_sales_cancelled": True}


@pytest.mark.parametrize("resume", [None, {}, {"cancelled": False}, {"foo": "bar"},
                                    {"order_id": ""}, {"order_id": None}, "junk"])
async def test_pick_order_garbage_resume_cancels(monkeypatch, resume):
    # 防御:非法 resume 一律按取消处理,绝不猜单
    _patch_interrupt(monkeypatch, resume)
    out = after_sales_pick_order({"order_id": None}, _config(Toolkit(order_options=OPTIONS)))
    assert out == {"after_sales_cancelled": True}


def test_pick_order_takes_no_writer_and_returns_only_state_updates():
    """interrupt 前零 writer 输出是硬约束:节点签名里根本没有 writer,返回值只有状态键
    (无 messages/turn_messages)。resume 重跑时 interrupt 前的事件会重放,订单卡片只
    能由服务层从 __interrupt__ 翻译。"""
    params = list(inspect.signature(after_sales_pick_order).parameters)
    assert params == ["state", "config"]
    assert "writer" not in params


@pytest.mark.parametrize("cancelled, expected", [
    (True, "after_sales_cancel_reply"),
    (False, "after_sales_fetch_order"),
    (None, "after_sales_fetch_order"),
])
def test_route_after_pick(cancelled, expected):
    assert route_after_pick({"after_sales_cancelled": cancelled}) == expected


# ── 取消出口 ──────────────────────────────────────────────────────────────

async def test_cancel_reply_emits_reply_frame_and_messages():
    writer: list[dict] = []
    out = await after_sales_cancel_reply({}, writer.append)

    assert writer == [{"type": "reply", "text": AFTER_SALES_CANCEL_REPLY,
                       "kind": "after_sales_cancelled"}]
    assert out == {
        "reply_text": AFTER_SALES_CANCEL_REPLY,
        "messages": [AIMessage(content=AFTER_SALES_CANCEL_REPLY)],
        "turn_messages": [AIMessage(content=AFTER_SALES_CANCEL_REPLY)],
    }
