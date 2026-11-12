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
一律不抛、只回 order_lookup_ok;工具列表每轮经 config 的 Toolkit 注入(图只 build 一次,
业务工具面与 agent/tools 节点同款逐轮装配),Settings 由工厂闭包注入。

after_sales_retrieve 节点(本文件末节):order scope → expand_query(可注入,None =
单查询原话)→ 多查询工具;扩写超时/异常只降级单查询、检索照常(F2);policy scope /
工具缺席 → query_faq 单路;证据/sources/落池口径与 retrieve_knowledge 逐字一致,
检索任何异常一律空证据不炸图。
"""
import asyncio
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
    make_after_sales_retrieve_node,
    route_after_pick,
    route_after_slot,
)
from app.graph.prompts import AFTER_SALES_CANCEL_REPLY
from app.graph.state import Toolkit
from app.tools import mock_data
from app.tools.knowledge import _HINT_GATE
from tests.fakes import ScriptedChatModel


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
    node = make_after_sales_fetch_order(_settings())
    out = await node({"order_id": "1001"}, _config(Toolkit([_order_tool(order)], None, None)))
    assert out == {"order_data": order, "order_lookup_ok": True}


async def test_fetch_order_unknown_order_is_false():
    unknown = mock_data.random_order("9999")
    assert "error" in unknown
    node = make_after_sales_fetch_order(_settings())
    out = await node({"order_id": "9999"}, _config(Toolkit([_order_tool(unknown)], None, None)))
    assert out == {"order_data": None, "order_lookup_ok": False}


async def test_fetch_order_tool_raises_is_false():
    @tool("query_order")
    async def boom(order_id: str) -> str:
        """查询订单(抛错假件)。"""
        raise RuntimeError("upstream down")

    node = make_after_sales_fetch_order(_settings())
    out = await node({"order_id": "1001"}, _config(Toolkit([boom], None, None)))
    assert out == {"order_data": None, "order_lookup_ok": False}


async def test_fetch_order_missing_tool_is_false():
    node = make_after_sales_fetch_order(_settings())
    out = await node({"order_id": "1001"}, _config(Toolkit([], None, None)))
    assert out == {"order_data": None, "order_lookup_ok": False}


async def test_fetch_order_bad_json_is_false():
    @tool("query_order")
    async def garbage(order_id: str) -> str:
        """查询订单(坏出参假件)。"""
        return "not-json"

    node = make_after_sales_fetch_order(_settings())
    out = await node({"order_id": "1001"}, _config(Toolkit([garbage], None, None)))
    assert out == {"order_data": None, "order_lookup_ok": False}


async def test_fetch_order_missing_state_order_id_is_false():
    # 路由保证 pick 后才进来;防御分支:无单号不调工具、直接 False
    node = make_after_sales_fetch_order(_settings())
    out = await node({"order_id": None},
                     _config(Toolkit([_order_tool(mock_data.random_order("1001"))], None, None)))
    assert out == {"order_data": None, "order_lookup_ok": False}


# ── 售后检索节点 ──────────────────────────────────────────────────────────

def _retrieve_config(toolkit: Toolkit) -> RunnableConfig:
    return {"configurable": {"thread_id": "88", "toolkit": toolkit}}


def _retrieve_state(scope: str | None = "order", resolved: str = "这个能退吗",
                    order_data: dict | None = None) -> dict:
    return {"after_sales_scope": scope, "resolved_question": resolved,
            "order_data": order_data}


def make_recording_asr(payload: str, calls: list):
    """固定出参 + 调用记录的假多查询检索。"""

    @tool("after_sales_retrieve")
    async def fake_asr(queries: list[str]) -> str:
        """多查询政策检索(单测假件)。"""
        calls.append(list(queries))
        return payload

    return fake_asr


class _ExpandRecorder:
    """扩写 LLM 假件:记录收到的消息(观测 order_summary 注入),按脚本回 JSON。"""

    def __init__(self, queries: list[str]):
        self.reply = json.dumps({"queries": queries}, ensure_ascii=False)
        self.seen: list = []

    async def ainvoke(self, messages, *args, **kwargs):
        self.seen.append(list(messages))
        return AIMessage(content=self.reply)


EVIDENCE = [{"question": "退货条件", "answer": "签收后 7 天内可退", "score": 0.9}]


async def test_retrieve_node_order_scope_expands_then_multi_tool():
    calls: list = []
    expand = _ExpandRecorder(["七天无理由条件", "退货运费"])
    asr = make_recording_asr(json.dumps({"results": EVIDENCE}, ensure_ascii=False), calls)
    writer: list[dict] = []
    node = make_after_sales_retrieve_node(_settings(), expand)
    out = await node(_retrieve_state(order_data={"order_id": "1001", "status": "已签收"}),
                     _retrieve_config(Toolkit([], None, None, asr)), writer.append)

    assert calls == [["七天无理由条件", "退货运费"]]
    # 订单摘要进扩写 prompt(取单后才扩写,摘要带订单号)
    human = expand.seen[0][-1]
    assert "订单摘要" in human.content and "1001" in human.content
    assert out == {"evidence": EVIDENCE, "evidence_pooled": False,
                   "expanded_queries": ["七天无理由条件", "退货运费"]}
    assert writer == [{"type": "sources", "conversation_id": "88", "items": EVIDENCE}]


async def test_retrieve_node_order_scope_without_expand_llm_single_query():
    """expand_llm None(缺省注入):不扩写,单查询 = resolved 原话。"""
    calls: list = []
    asr = make_recording_asr(json.dumps({"results": EVIDENCE}, ensure_ascii=False), calls)
    node = make_after_sales_retrieve_node(_settings(), None)
    out = await node(_retrieve_state(resolved="订单 1001 能退吗"),
                     _retrieve_config(Toolkit([], None, None, asr)), lambda _e: None)

    assert calls == [["订单 1001 能退吗"]]
    assert out["expanded_queries"] == ["订单 1001 能退吗"]


async def test_retrieve_node_order_summary_absent_without_order_data():
    """order_data 缺(取单失败仍进检索):订单摘要段整体不出现,不递空壳语境。"""
    calls: list = []
    expand = _ExpandRecorder(["退货条件"])
    asr = make_recording_asr(json.dumps({"results": EVIDENCE}, ensure_ascii=False), calls)
    node = make_after_sales_retrieve_node(_settings(), expand)
    await node(_retrieve_state(order_data=None),
               _retrieve_config(Toolkit([], None, None, asr)), lambda _e: None)

    human = expand.seen[0][-1]
    assert "订单摘要" not in human.content


async def test_retrieve_node_policy_scope_falls_back_to_query_faq():
    """policy scope(或工具缺席)→ query_faq 单路,与 ch05 检索节点同款调用面。"""
    calls: list = []

    @tool
    async def fake_query_faq(keyword: str, category: str = "") -> str:
        """固定出参的假检索工具(单测用)。"""
        calls.append(dict(keyword=keyword, category=category))
        return json.dumps({"results": EVIDENCE}, ensure_ascii=False)

    writer: list[dict] = []
    node = make_after_sales_retrieve_node(_settings(), None)
    out = await node(_retrieve_state(scope="policy", resolved="退货政策是什么"),
                     _retrieve_config(Toolkit([], fake_query_faq, None)), writer.append)

    assert calls == [{"keyword": "退货政策是什么", "category": ""}]
    assert out == {"evidence": EVIDENCE, "evidence_pooled": False,
                   "expanded_queries": ["退货政策是什么"]}
    assert writer == [{"type": "sources", "conversation_id": "88", "items": EVIDENCE}]


async def test_retrieve_node_order_scope_without_multi_tool_falls_back():
    """order scope 但 toolkit 没带多查询工具(降级形态)→ 同样回落 query_faq。"""
    calls: list = []

    @tool
    async def fake_query_faq(keyword: str, category: str = "") -> str:
        """固定出参的假检索工具(单测用)。"""
        calls.append(keyword)
        return json.dumps({"results": EVIDENCE}, ensure_ascii=False)

    node = make_after_sales_retrieve_node(_settings(), None)
    out = await node(_retrieve_state(resolved="这个能退吗"),
                     _retrieve_config(Toolkit([], fake_query_faq, None)), lambda _e: None)

    assert calls == ["这个能退吗"]
    assert out["evidence"] == EVIDENCE


async def test_retrieve_node_evidence_capped_to_rerank_top_k():
    """D13 售后路同口径:工具出真实形态的 interleave 首尾序(第 2 名在末尾),证据与
    sources 都按排名键 n 截到 rerank_top_k(默认 5)——保留排名 1..5、保持交错相对序
    [1,3,4,5,2];按位置切会丢第 2 名、留下第 6 名。"""
    ranked = [1, 3, 4, 5, 6, 7, 8, 9, 10, 2]      # app/knowledge/retriever.py 的真实出参序
    ten = [{"n": n, "question": f"q{n}", "answer": f"a{n}", "score": 1 - n / 100}
           for n in ranked]
    asr = make_recording_asr(json.dumps({"results": ten}, ensure_ascii=False), [])
    writer: list[dict] = []
    node = make_after_sales_retrieve_node(_settings(), None)
    out = await node(_retrieve_state(), _retrieve_config(Toolkit([], None, None, asr)),
                     writer.append)

    assert [e["n"] for e in out["evidence"]] == [1, 3, 4, 5, 2]
    assert writer == [{"type": "sources", "conversation_id": "88", "items": out["evidence"]}]

    # policy 单查询路(query_faq)同款截:K=2 且工具只回交错序 [1,3,4](排名 2 未召回)
    # → 只留排名 1,不按位置补第 6 名形态的尾部条目
    @tool
    async def fake_query_faq(keyword: str, category: str = "") -> str:
        """固定出参的假检索工具(单测用)。"""
        return json.dumps({"results": ten[:3]}, ensure_ascii=False)   # n = 1,3,4

    writer2: list[dict] = []
    node2 = make_after_sales_retrieve_node(_settings(rerank_top_k=2), None)
    out2 = await node2(_retrieve_state(scope="policy", resolved="退货政策是什么"),
                       _retrieve_config(Toolkit([], fake_query_faq, None)), writer2.append)
    assert [e["n"] for e in out2["evidence"]] == [1]
    assert writer2[0]["items"] == out2["evidence"]


async def test_retrieve_node_gate_hint_pools_like_retrieval_node():
    """落池口径与 retrieve_knowledge 逐字一致:空证据 + hint==_HINT_GATE → pooled=True,
    不发空 sources 帧。"""
    asr = make_recording_asr(json.dumps({"results": [], "hint": _HINT_GATE}, ensure_ascii=False), [])
    writer: list[dict] = []
    node = make_after_sales_retrieve_node(_settings(), None)
    out = await node(_retrieve_state(), _retrieve_config(Toolkit([], None, None, asr)), writer.append)

    assert writer == []                             # 零证据不发空 sources
    assert out == {"evidence": [], "evidence_pooled": True, "expanded_queries": ["这个能退吗"]}


async def test_retrieve_node_tool_raises_degrades_to_empty_evidence():
    """工具抛错/超时/坏 JSON 一律降级 {"evidence": []},绝不向图抛异常(spec §9)。"""
    @tool("after_sales_retrieve")
    async def boom(queries: list[str]) -> str:
        """多查询检索(抛错假件)。"""
        raise RuntimeError("upstream down")

    writer: list[dict] = []
    node = make_after_sales_retrieve_node(_settings(), None)
    out = await node(_retrieve_state(), _retrieve_config(Toolkit([], None, None, boom)), writer.append)

    assert out == {"evidence": [], "evidence_pooled": False, "expanded_queries": ["这个能退吗"]}
    assert writer == []


async def test_retrieve_node_expand_timeout_degrades_to_single_query_but_still_retrieves():
    """F2:扩写超时只降级为单查询原话,检索工具照常调用(证据来自工具,spec §9:
    可答的问题不能因扩写失败变成空证据/「无法回答」)。"""
    calls: list = []

    class _HangingExpand:
        async def ainvoke(self, messages, *args, **kwargs):
            await asyncio.sleep(5)                  # 超过 0.01s 预算 → TimeoutError
            return AIMessage(content='{"queries": ["x"]}')

    asr = make_recording_asr(json.dumps({"results": EVIDENCE}, ensure_ascii=False), calls)
    writer: list[dict] = []
    node = make_after_sales_retrieve_node(_settings(preprocess_timeout_seconds=0.01),
                                          _HangingExpand())
    out = await node(_retrieve_state(), _retrieve_config(Toolkit([], None, None, asr)),
                     writer.append)

    assert calls == [["这个能退吗"]]                 # 扩写超时 → 单查询原话,工具仍被调
    assert out == {"evidence": EVIDENCE, "evidence_pooled": False,
                   "expanded_queries": ["这个能退吗"]}
    assert writer == [{"type": "sources", "conversation_id": "88", "items": EVIDENCE}]


async def test_retrieve_node_expand_exception_also_degrades_but_still_retrieves():
    """F2:扩写抛异常(非超时)同一处理——降级单查询,检索照常。"""
    calls: list = []

    class _BoomExpand:
        async def ainvoke(self, messages, *args, **kwargs):
            raise RuntimeError("expand upstream down")

    asr = make_recording_asr(json.dumps({"results": EVIDENCE}, ensure_ascii=False), calls)
    node = make_after_sales_retrieve_node(_settings(), _BoomExpand())
    out = await node(_retrieve_state(), _retrieve_config(Toolkit([], None, None, asr)),
                     lambda _e: None)

    assert calls == [["这个能退吗"]]
    assert out["evidence"] == EVIDENCE
    assert out["expanded_queries"] == ["这个能退吗"]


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


# ── ch09 T11:trace 数据面透传——检索/取单调用带节点注入的 config ──────────────────


class _ConfigRecorder:
    """假工具:记录 ainvoke 收到的 kwargs(与 @tool 假件同调用面)。"""

    def __init__(self, name: str, result: str) -> None:
        self.name = name
        self.result = result
        self.calls: list[dict] = []

    async def ainvoke(self, args: dict, **kwargs):
        self.calls.append({"args": args, **kwargs})
        return self.result


async def test_retrieve_node_multi_tool_receives_config():
    recorder = _ConfigRecorder("after_sales_retrieve",
                               json.dumps({"results": EVIDENCE}, ensure_ascii=False))
    node = make_after_sales_retrieve_node(_settings(), None)
    out = await node(_retrieve_state(), _retrieve_config(Toolkit([], None, None, recorder)),
                     lambda _e: None)

    assert out["evidence"] == EVIDENCE
    (call,) = recorder.calls
    assert call["config"]["configurable"]["thread_id"] == "88"


async def test_retrieve_node_query_faq_fallback_receives_config():
    recorder = _ConfigRecorder("query_faq",
                               json.dumps({"results": EVIDENCE}, ensure_ascii=False))
    node = make_after_sales_retrieve_node(_settings(), None)
    out = await node(_retrieve_state(scope="policy", resolved="退货政策是什么"),
                     _retrieve_config(Toolkit([], recorder, None)), lambda _e: None)

    assert out["evidence"] == EVIDENCE
    (call,) = recorder.calls
    assert call["config"]["configurable"]["thread_id"] == "88"


async def test_fetch_order_forwards_config_to_registry(monkeypatch):
    """取单的 registry.execute 带 trace_config=节点 config(与其余三处 execute 同口径)。"""
    import app.graph.nodes.after_sales as after_sales_mod

    seen: list = []
    real_registry = after_sales_mod.ToolRegistry

    class _SpyRegistry(real_registry):
        async def execute(self, tool_call, **kwargs):
            seen.append(kwargs.get("trace_config"))
            return await super().execute(tool_call, **kwargs)

    monkeypatch.setattr(after_sales_mod, "ToolRegistry", _SpyRegistry)
    order = mock_data.random_order("1001")
    toolkit = Toolkit([_order_tool(order)], None, None)
    config = _config(toolkit)
    node = make_after_sales_fetch_order(_settings())
    out = await node({"order_id": "1001"}, config)

    assert out == {"order_data": order, "order_lookup_ok": True}
    (trace_config,) = seen
    assert trace_config is config     # 节点原样透传 LangGraph 注入的那份 config
