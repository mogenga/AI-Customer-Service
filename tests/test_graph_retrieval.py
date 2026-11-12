# tests/test_graph_retrieval.py
"""检索节点 + 置信度闸单测:retrieve_knowledge 调 query_faq 出证据/发 sources 事件/坏出参兜底/
超时即降级/evidence_pooled 三源判定;confidence_gate 三分支(ch09 起按证据置信度裁决:
高分放行、低分落池拒答、空证据沿用检索节点结论不重复落池),gate_route 两向路由。

fake query_faq 用 @tool 包「返回固定 JSON 字符串的 async 函数」(出参契约先例:
tests/test_tools_knowledge.py)——节点拿到的是 BaseTool,ainvoke 调用面与 ch04 真工具一致;
fake writer 用 list.append 收集(LangGraph 注入的 StreamWriter 本就是单参 callable)。
Settings 经工厂闭包注入(_env_file=None 单测封闭,先例 test_graph_agent.py);闸阈值同走
config 的 settings 键(build_graph 编译产物同款),直调闸时钉 0.5,不吃 .env / T14 校准值漂移。
钉死的是编排/兜底/路由语义,不掺真检索外呼——检索逻辑复用 ch04,由其自身测试保障。
"""
import asyncio
import json
import time

import pytest
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.core.config import Settings
from app.graph.nodes.replies import fallback_reply
from app.graph.nodes.retrieval import confidence_gate, gate_route, make_retrieve_knowledge
from app.graph.prompts import FALLBACK_REPLY
from app.graph.state import Toolkit
from app.services.evidence_confidence import compute_evidence_confidence
from app.tools.knowledge import _HINT_DRIFT, _HINT_GATE, _HINT_MISS


def _settings(**over) -> Settings:
    kw = {
        "_env_file": None,  # 屏蔽 .env:单测封闭(先例:tests/test_graph_agent.py _settings)
        "llm_base_url": "https://api.test/v1",
        "llm_api_key": "sk-test",
        "llm_model": "test-model",
    }
    kw.update(over)
    return Settings(**kw)


def make_fake_query_faq(payload: str, delay: float = 0.0):
    """@tool 包一层固定出参的 async 函数:签名同 ch04 query_faq(keyword + 可选 category),
    ainvoke({"keyword": ..., "category": ""}) 与真工具同调用面,返回固定 JSON 串;
    delay>0 模拟上游卡死(超时预算用)。"""

    @tool
    async def fake_query_faq(keyword: str, category: str = "") -> str:
        """固定出参的假检索工具(单测用)。"""
        if delay:
            await asyncio.sleep(delay)
        return payload

    return fake_query_faq


def make_boom_query_faq():
    """@tool 包一层必抛错的假检索工具(异常降级 + evidence_pooled=False 用)。"""

    @tool
    async def boom_query_faq(keyword: str, category: str = "") -> str:
        """必抛错的假检索工具(单测用)。"""
        raise RuntimeError("upstream down")

    return boom_query_faq


def _config(toolkit: Toolkit, cid: str = "c-1", settings: Settings | None = None) -> RunnableConfig:
    """节点 config(build_graph 编译产物同款);settings 可选:闸阈值走它,不传则闸落回全局。"""
    configurable = {"toolkit": toolkit, "thread_id": cid}
    if settings is not None:
        configurable["settings"] = settings
    return {"configurable": configurable}


def _gate_config(toolkit: Toolkit, cid: str = "c-1") -> RunnableConfig:
    """直调闸的 config:阈值钉 0.5(占位值),不读 .env、不随 T14 校准值漂移。"""
    return _config(toolkit, cid, _settings(evidence_confidence_threshold=0.5))


class RecordingSink:
    """low_conf_sink 记录器:签名同 make_low_conf_sink 产物(Task 3 + I1 返回 bool),只记调用;
    默认回报 True(行已入库),模拟「吞掉的插入失败」的子类见 FailSink。"""

    def __init__(self, inserted: bool = True) -> None:
        self.inserted = inserted
        self.calls: list[dict] = []

    async def __call__(self, raw_question, source, reason, conversation_id=None, *,
                       original_question=None, retrieved_chunks=None) -> bool:
        self.calls.append({"raw_question": raw_question, "source": source, "reason": reason,
                           "conversation_id": conversation_id,
                           "original_question": original_question,
                           "retrieved_chunks": retrieved_chunks})
        return self.inserted


async def test_retrieve_emits_sources_and_evidence():
    node = make_retrieve_knowledge(_settings())
    fake = make_fake_query_faq(json.dumps({"results": [{"n": 1, "answer": "7 天无理由"}]}, ensure_ascii=False))
    writer = []
    out = await node({"resolved_question": "退货政策"}, _config(toolkit=Toolkit([], fake, None), cid="88"), writer.append)
    assert out == {"evidence": [{"n": 1, "answer": "7 天无理由"}], "evidence_pooled": False}
    assert writer == [{"type": "sources", "conversation_id": "88",
                       "items": [{"n": 1, "answer": "7 天无理由"}]}]


async def test_evidence_capped_to_rerank_top_k():
    """D13:faq_top_k 管召回(工具回 10 条),rerank_top_k(默认 5)管进上下文与前端
    sources——按排名键 n 截 top K,而不是按数组位置截。

    真实出参是 interleave 首尾序(app/knowledge/retriever.py::interleave_first_last):
    [n=1,3,4,5,6,7,8,9,10,2](第 2 名在末尾,位置 i ≠ 排名 n)。按位置切 [:5] 会丢第 2 名、
    留下第 6 名;正确结果是"排名前 5"= n∈{1..5},且保留交错相对顺序 → [1,3,4,5,2]。"""
    node = make_retrieve_knowledge(_settings())   # rerank_top_k 默认 5
    ranked = [1, 3, 4, 5, 6, 7, 8, 9, 10, 2]      # _format_results 的真实交错形态
    ten = [{"n": n, "answer": f"答案{n}", "score": 1 - n / 100} for n in ranked]
    fake = make_fake_query_faq(json.dumps({"results": ten}, ensure_ascii=False))
    writer = []
    out = await node({"resolved_question": "退货政策"}, _config(toolkit=Toolkit([], fake, None)), writer.append)
    assert [e["n"] for e in out["evidence"]] == [1, 3, 4, 5, 2]   # 排名 top5,交错序保持
    assert len(writer) == 1 and writer[0]["type"] == "sources"
    assert writer[0]["items"] == out["evidence"]                  # sources 与证据同源

    # K 可配:工具只回交错序 [1,3,4](排名 2 未召回)且 K=2 → 只留排名 1,不按位置补
    node2 = make_retrieve_knowledge(_settings(rerank_top_k=2))
    writer2: list = []
    out2 = await node2({"resolved_question": "退货政策"},
                       _config(toolkit=Toolkit([], make_fake_query_faq(
                           json.dumps({"results": ten[:3]}, ensure_ascii=False)), None)),
                       writer2.append)
    assert [e["n"] for e in out2["evidence"]] == [1]
    assert [e["n"] for e in writer2[0]["items"]] == [1]


def test_cap_evidence_by_rank_key():
    """cap_evidence helper 契约(知识路与售后路共用):按 n 选、保输入相对序;
    缺 n 的条目按位置兜底(通用 fake 形态不丢证据);K 非正数 → 空(不误放行)。"""
    from app.graph.nodes.retrieval import cap_evidence

    ranked = [{"n": n} for n in (1, 3, 4, 5, 6, 7, 8, 9, 10, 2)]
    assert [e["n"] for e in cap_evidence(ranked, 5)] == [1, 3, 4, 5, 2]
    assert [e["n"] for e in cap_evidence(ranked, 1)] == [1]
    assert cap_evidence(ranked, 0) == []
    # 无 n 键(旧 fake/通用出参):位置即排名,削尾
    no_n = [{"answer": f"a{i}"} for i in range(4)]
    assert [e["answer"] for e in cap_evidence(no_n, 2)] == ["a0", "a1"]
    assert cap_evidence([], 5) == []


async def test_retrieve_bad_payload_yields_empty_evidence():
    node = make_retrieve_knowledge(_settings())
    # 无 results 键、hint 非闸文案(真工具没有这条出参形态)→ 降级且不认落池
    fake = make_fake_query_faq('{"hint": "别的提示"}')
    out = await node({"resolved_question": "代写论文"}, _config(toolkit=Toolkit([], fake, None)), writer := [])
    assert out == {"evidence": [], "evidence_pooled": False} and writer == []


async def test_retrieve_without_query_faq_degrades():
    node = make_retrieve_knowledge(_settings())
    out = await node({"resolved_question": "x"}, _config(toolkit=Toolkit([], None, None)), [])
    assert out == {"evidence": [], "evidence_pooled": False}


async def test_retrieve_times_out_fast_and_degrades():
    """F1:faq_tool_timeout_seconds 是硬预算——上游卡 0.5s,节点 0.05s 即降级返回(旧实现
    直 await 无 wait_for,上游抖动整轮挂 1-3 分钟零帧)。"""
    node = make_retrieve_knowledge(_settings(faq_tool_timeout_seconds=0.05))
    slow = make_fake_query_faq(json.dumps({"results": [{"n": 1, "answer": "不该拿到"}]}), delay=0.5)
    writer: list = []
    started = time.monotonic()
    out = await node({"resolved_question": "退货政策"}, _config(Toolkit([], slow, None)), writer.append)
    elapsed = time.monotonic() - started

    assert out == {"evidence": [], "evidence_pooled": False}   # 超时不算落池(工具内没走到闸)
    assert writer == []                                        # 无证据不发 sources
    assert elapsed < 0.4, f"超时预算未生效,耗时 {elapsed:.2f}s"


async def test_evidence_pooled_flags_three_empty_sources():
    """F3:evidence_pooled 只认真落了池的那一源——闸拦 hint(_HINT_GATE)→True;空关键词
    hint(_HINT_MISS,不落池)→False;工具异常(没走到闸)→False。"""
    node = make_retrieve_knowledge(_settings())
    gate = make_fake_query_faq(json.dumps({"results": [], "hint": _HINT_GATE}, ensure_ascii=False))
    assert await node({"resolved_question": "代写论文能做吗"}, _config(Toolkit([], gate, None)), []) == \
        {"evidence": [], "evidence_pooled": True}

    miss = make_fake_query_faq(json.dumps({"results": [], "hint": _HINT_MISS}, ensure_ascii=False))
    assert await node({"resolved_question": "   "}, _config(Toolkit([], miss, None)), []) == \
        {"evidence": [], "evidence_pooled": False}

    assert await node({"resolved_question": "x"}, _config(Toolkit([], make_boom_query_faq(), None)), []) == \
        {"evidence": [], "evidence_pooled": False}


async def test_drift_hint_does_not_mark_pooled():
    """索引漂移是独立 hint(非闸文案)→ 不认落池、不发 sources;照常走兜底话术。"""
    node = make_retrieve_knowledge(_settings())
    drift = make_fake_query_faq(json.dumps({"results": [], "hint": _HINT_DRIFT}, ensure_ascii=False))
    writer: list = []
    out = await node({"resolved_question": "邮费多少钱"}, _config(Toolkit([], drift, None)),
                     writer.append)
    assert out == {"evidence": [], "evidence_pooled": False}
    assert writer == []


async def test_retrieve_node_passes_config_to_query_faq():
    """ch09 T11:trace 数据面透传——检索调用带节点注入的 config,query_faq 作为 tool span
    进当前 trace(config 无 callbacks 时 LangChain 语义上是 no-op,业务输入输出不变)。"""
    seen: list = []

    @tool
    async def fake_query_faq(keyword: str, category: str = "", config: RunnableConfig = None) -> str:
        """记录 config 的假检索工具(单测用)。"""
        seen.append(config)
        return json.dumps({"results": [{"n": 1, "answer": "7 天无理由"}]}, ensure_ascii=False)

    node = make_retrieve_knowledge(_settings())
    cfg = _config(toolkit=Toolkit([], fake_query_faq, None), cid="88")
    out = await node({"resolved_question": "退货政策"}, cfg, [].append)

    assert out == {"evidence": [{"n": 1, "answer": "7 天无理由"}], "evidence_pooled": False}
    (received,) = seen
    assert received["configurable"]["thread_id"] == "88"


async def test_gate_and_route():
    # ch09 起闸按证据置信度裁决:无分数的坏条目算 0 分(不再「非空即过」),无 sink 也照拦
    out = await confidence_gate({"evidence": [{}]}, _gate_config(Toolkit()))
    assert out["evidence_ok"] is False and out["evidence_confidence"] == 0.0
    assert gate_route({"evidence_ok": True}) == "agent"
    assert gate_route({"evidence_ok": False}) == "fallback_reply"
    assert gate_route({}) == "fallback_reply"


# ── ch09:图级证据置信度闸(spec D10 三分支) ──────────────────────────

def test_confidence_threshold_placeholder_default():
    """T4 产出:占位阈值 0.5(T14 用评估集校准后回填,届时本断言随新值更新)。"""
    assert _settings().evidence_confidence_threshold == 0.5


_LOW_EVIDENCE = [
    {"n": 1, "chunk_id": 11, "section_path": "售后 > 退换", "question": "代写论文能做吗",
     "answer": "仅支持电商咨询", "category": "售后", "score": 0.2},
    {"n": 2, "chunk_id": 12, "section_path": "售后 > 退换", "question": "论文代写",
     "answer": "不支持", "category": "售后", "score": 0.1},
]


async def test_gate_passes_when_confidence_above_threshold():
    """0.9 分单条证据 → confidence=0.758 ≥ τ(0.5) → 放行;闸自身不落池、不调 sink。"""
    sink = RecordingSink()
    out = await confidence_gate(
        {"evidence": [{"n": 1, "chunk_id": 1, "question": "退货政策", "answer": "7 天",
                       "score": 0.9}]},
        _gate_config(Toolkit([], None, sink)))

    assert out == {"evidence_ok": True, "evidence_pooled": False,
                   "evidence_confidence": pytest.approx(0.7583333)}
    assert sink.calls == []


async def test_gate_blocks_and_pools_with_snapshot():
    """低分证据(0.2/0.1 → confidence 0.125 < 0.5)→ sink 收到用户原话/召回快照/分数+阈值;
    返回 evidence_pooled=True(本闸确实落了池),回兜底话术。"""
    sink = RecordingSink()
    out = await confidence_gate(
        {"evidence": _LOW_EVIDENCE, "user_message": "那个能做吗",
         "resolved_question": "代写论文能做吗"},
        _gate_config(Toolkit([], None, sink), cid="c-9"))

    assert out == {"evidence_ok": False, "evidence_pooled": True,
                   "evidence_confidence": pytest.approx(0.125)}
    (call,) = sink.calls
    # raw_question 取检索问法(与工具闸的 keyword 同栏);用户原话另经 original_question 落栏
    assert call["raw_question"] == "代写论文能做吗"
    assert call["source"] == "retrieval_low_conf"
    assert call["conversation_id"] == "c-9"
    assert call["original_question"] == "那个能做吗"
    # reason:分数与阈值逐字 + 信号明细 JSON(ensure_ascii=False)
    assert call["reason"].startswith("evidence_confidence=0.125 < 0.5 ")
    assert '"top1_score": 0.2' in call["reason"]
    assert '"valid_count": 0' in call["reason"]
    # 快照按排名 n 升序、只留审核页六字段(category 掉;不足 5 条全留)
    assert call["retrieved_chunks"] == [
        {"n": 1, "chunk_id": 11, "section_path": "售后 > 退换",
         "question": "代写论文能做吗", "answer": "仅支持电商咨询", "score": 0.2},
        {"n": 2, "chunk_id": 12, "section_path": "售后 > 退换",
         "question": "论文代写", "answer": "不支持", "score": 0.1},
    ]


async def test_gate_empty_evidence_does_not_repool():
    """空/缺证据:工具级闸在 ch04 内已落池,图级闸不重复落池——不调 sink;
    evidence_pooled 沿用检索节点结论(spec D10:维持现状),不谎报也不清掉。"""
    sink = RecordingSink()
    toolkit = Toolkit([], None, sink)

    # 未落池(空关键词/超时等源)→ evidence_pooled 保持 None
    assert await confidence_gate({"evidence": [], "evidence_pooled": None},
                                 _config(toolkit)) == {
        "evidence_ok": False, "evidence_pooled": None, "evidence_confidence": None}
    # 未走检索(非知识路)→ evidence 缺失同样不调 sink
    assert await confidence_gate({"evidence": None}, _config(toolkit)) == {
        "evidence_ok": False, "evidence_pooled": None, "evidence_confidence": None}
    # 工具级闸已落池(True)→ 原样沿用,fallback 的 low_conf 帧语义不被图级闸抹掉
    assert await confidence_gate({"evidence": [], "evidence_pooled": True},
                                 _config(toolkit)) == {
        "evidence_ok": False, "evidence_pooled": True, "evidence_confidence": None}
    assert sink.calls == []


async def test_gate_threshold_read_from_injected_settings(monkeypatch):
    """T4 评审项:阈值必须取 config 注入的 Settings,而非回落全局默认。

    单个 0.9 分证据 → confidence=0.758;注入 τ=0.9 时 0.758 < 0.9 → 拦下。若错误地
    回落 get_settings() 默认 0.5,同一证据会放行;若根本不读注入对象,get_settings
    的 assertion 会炸。两条合起来钉死「阈值来自哪份 Settings」。"""
    from app.graph.nodes import retrieval as retrieval_mod

    def _never_called():
        raise AssertionError("闸回落了全局 get_settings();阈值必须取 config 注入的 Settings")

    monkeypatch.setattr(retrieval_mod, "get_settings", _never_called)
    sink = RecordingSink()
    out = await confidence_gate(
        {"evidence": [{"n": 1, "chunk_id": 1, "question": "退货政策", "answer": "7 天",
                       "score": 0.9}]},
        _config(Toolkit([], None, sink), settings=_settings(evidence_confidence_threshold=0.9)))

    assert out["evidence_ok"] is False
    assert out["evidence_confidence"] == pytest.approx(0.7583333)
    assert out["evidence_pooled"] is True   # 真拦下且落了池(按注入阈值裁决)
    assert len(sink.calls) == 1
    assert " < 0.9 " in sink.calls[0]["reason"]   # reason 里的阈值逐字是注入值


async def test_gate_boundary_score_equal_threshold_passes():
    """D10 是 ≥ τ:score 恰等于阈值必须放行(边界不可写成 >)。"""
    evidence = [{"n": 1, "chunk_id": 1, "question": "退货政策", "answer": "7 天",
                 "score": 0.9}]
    score, _signals = compute_evidence_confidence(evidence)
    assert score == pytest.approx(0.7583333)

    passing = await confidence_gate(
        {"evidence": evidence},
        _config(Toolkit(), settings=_settings(evidence_confidence_threshold=score)))
    assert passing == {"evidence_ok": True, "evidence_pooled": False,
                       "evidence_confidence": score}

    # 阈值比分数高一丁点(同一浮点口径下 score < threshold)→ 必须拦
    blocked = await confidence_gate(
        {"evidence": evidence},
        _config(Toolkit(), settings=_settings(evidence_confidence_threshold=score + 1e-9)))
    assert blocked["evidence_ok"] is False


async def test_gate_without_sink_still_blocks():
    """low_conf_sink None(单测/无 DB 形态)→ 不抛,照常拒答;evidence_pooled=False
    ——没有真落池就不能说落了池。"""
    out = await confidence_gate(
        {"evidence": _LOW_EVIDENCE, "user_message": "代写论文能做吗"},
        _gate_config(Toolkit([], None, None)))

    assert out == {"evidence_ok": False, "evidence_pooled": False,
                   "evidence_confidence": pytest.approx(0.125)}


async def test_gate_sink_failure_does_not_block_refusal():
    """best-effort:落池异常只 warn,拒答路径照走;没写成 → evidence_pooled=False。"""
    class BoomSink:
        async def __call__(self, *args, **kwargs):
            raise RuntimeError("db down")

    out = await confidence_gate(
        {"evidence": _LOW_EVIDENCE, "user_message": "代写论文能做吗"},
        _gate_config(Toolkit([], None, BoomSink())))

    assert out == {"evidence_ok": False, "evidence_pooled": False,
                   "evidence_confidence": pytest.approx(0.125)}


async def test_gate_sink_reports_false_yields_no_low_conf_frame():
    """I1:生产 sink 是 best-effort——插入异常被它自己吞掉、返回 False。闸必须据此把
    evidence_pooled 记 False,fallback_reply 才不会对用户谎报「本题已记入待补知识池」。"""
    sink = RecordingSink(inserted=False)      # 模拟 make_low_conf_sink 吞掉插入失败
    state = {"evidence": _LOW_EVIDENCE, "user_message": "代写论文能做吗"}
    out = await confidence_gate(state, _gate_config(Toolkit([], None, sink)))

    assert out == {"evidence_ok": False, "evidence_pooled": False,
                   "evidence_confidence": pytest.approx(0.125)}
    assert len(sink.calls) == 1               # sink 确实被调了(只是没写成)

    writer: list = []
    await fallback_reply({**state, **out}, _config(Toolkit(), cid="c-9"), writer.append)
    assert writer == [{"type": "reply", "text": FALLBACK_REPLY, "kind": "fallback"}]  # 无 low_conf 帧
