# tests/test_graph_retrieval.py
"""检索节点 + 置信度闸单测:retrieve_knowledge 调 query_faq 出证据/发 sources 事件/坏出参兜底,
confidence_gate 非空即过,gate_route 两向路由。

fake query_faq 用 @tool 包「返回固定 JSON 字符串的 async 函数」(出参契约先例:
tests/test_tools_knowledge.py)——节点拿到的是 BaseTool,ainvoke 调用面与 ch04 真工具一致;
fake writer 用 list.append 收集(LangGraph 注入的 StreamWriter 本就是单参 callable)。
钉死的是编排/兜底/路由语义,不掺真检索外呼——检索逻辑复用 ch04,由其自身测试保障。
"""
import json

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.graph.nodes.retrieval import confidence_gate, gate_route, retrieve_knowledge
from app.graph.state import Toolkit


def make_fake_query_faq(payload: str):
    """@tool 包一层固定出参的 async 函数:签名同 ch04 query_faq(keyword + 可选 category),
    ainvoke({"keyword": ..., "category": ""}) 与真工具同调用面,返回固定 JSON 串。"""

    @tool
    async def fake_query_faq(keyword: str, category: str = "") -> str:
        """固定出参的假检索工具(单测用)。"""
        return payload

    return fake_query_faq


def _config(toolkit: Toolkit, cid: str = "c-1") -> RunnableConfig:
    return {"configurable": {"toolkit": toolkit, "thread_id": cid}}


async def test_retrieve_emits_sources_and_evidence():
    fake = make_fake_query_faq(json.dumps({"results": [{"n": 1, "answer": "7 天无理由"}]}, ensure_ascii=False))
    writer = []
    out = await retrieve_knowledge({"resolved_question": "退货政策"}, _config(toolkit=Toolkit([], fake, None), cid="88"), writer.append)
    assert out == {"evidence": [{"n": 1, "answer": "7 天无理由"}]}
    assert writer == [{"type": "sources", "conversation_id": "88",
                       "items": [{"n": 1, "answer": "7 天无理由"}]}]


async def test_retrieve_bad_payload_yields_empty_evidence():
    fake = make_fake_query_faq('{"hint": "检索证据不足,请告知用户暂无法回答"}')   # 无 results 键
    out = await retrieve_knowledge({"resolved_question": "代写论文"}, _config(toolkit=Toolkit([], fake, None)), writer := [])
    assert out == {"evidence": []} and writer == []


async def test_retrieve_without_query_faq_degrades():
    out = await retrieve_knowledge({"resolved_question": "x"}, _config(toolkit=Toolkit([], None, None)), [])
    assert out == {"evidence": []}


async def test_gate_and_route():
    assert await confidence_gate({"evidence": [{}]}) == {"evidence_ok": True}
    assert await confidence_gate({"evidence": []}) == {"evidence_ok": False}
    assert gate_route({"evidence_ok": True}) == "agent"
    assert gate_route({"evidence_ok": False}) == "fallback_reply"
    assert gate_route({}) == "fallback_reply"
