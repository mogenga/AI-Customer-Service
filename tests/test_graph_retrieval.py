# tests/test_graph_retrieval.py
"""检索节点 + 置信度闸单测:retrieve_knowledge 调 query_faq 出证据/发 sources 事件/坏出参兜底/
超时即降级/evidence_pooled 三源判定,confidence_gate 非空即过,gate_route 两向路由。

fake query_faq 用 @tool 包「返回固定 JSON 字符串的 async 函数」(出参契约先例:
tests/test_tools_knowledge.py)——节点拿到的是 BaseTool,ainvoke 调用面与 ch04 真工具一致;
fake writer 用 list.append 收集(LangGraph 注入的 StreamWriter 本就是单参 callable)。
Settings 经工厂闭包注入(_env_file=None 单测封闭,先例 test_graph_agent.py)。
钉死的是编排/兜底/路由语义,不掺真检索外呼——检索逻辑复用 ch04,由其自身测试保障。
"""
import asyncio
import json
import time

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.core.config import Settings
from app.graph.nodes.retrieval import confidence_gate, gate_route, make_retrieve_knowledge
from app.graph.state import Toolkit
from app.tools.knowledge import _HINT_GATE, _HINT_MISS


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


def _config(toolkit: Toolkit, cid: str = "c-1") -> RunnableConfig:
    return {"configurable": {"toolkit": toolkit, "thread_id": cid}}


async def test_retrieve_emits_sources_and_evidence():
    node = make_retrieve_knowledge(_settings())
    fake = make_fake_query_faq(json.dumps({"results": [{"n": 1, "answer": "7 天无理由"}]}, ensure_ascii=False))
    writer = []
    out = await node({"resolved_question": "退货政策"}, _config(toolkit=Toolkit([], fake, None), cid="88"), writer.append)
    assert out == {"evidence": [{"n": 1, "answer": "7 天无理由"}], "evidence_pooled": False}
    assert writer == [{"type": "sources", "conversation_id": "88",
                       "items": [{"n": 1, "answer": "7 天无理由"}]}]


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


async def test_gate_and_route():
    assert await confidence_gate({"evidence": [{}]}) == {"evidence_ok": True}
    assert await confidence_gate({"evidence": []}) == {"evidence_ok": False}
    assert gate_route({"evidence_ok": True}) == "agent"
    assert gate_route({"evidence_ok": False}) == "fallback_reply"
    assert gate_route({}) == "fallback_reply"
