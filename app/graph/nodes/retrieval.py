# app/graph/nodes/retrieval.py
"""知识路两件:检索节点 retrieve_knowledge、置信度闸 confidence_gate(附条件边路由
gate_route)。复用 ch04 检索器与检索闸,本章零检索逻辑重写——节点只是程序化调用
query_faq 工具本体(ch04 make_query_faq 产物),改写/检索/落池全在工具内继承;
闸做最简判定(证据非空即过),零召回/低分在 ch04 工具内已落池,这里只看空不空,
拦截交给 fallback_reply 节点回固定兜底话术,不进 Agent。

依赖取用沿全章约定:config: RunnableConfig 由 LangGraph 注入,configurable 里拿
Toolkit 与 thread_id;writer: StreamWriter 由 LangGraph 注入(单参 callable),
单测直接传 list.append 收集。
"""
import json
import logging

from langchain_core.runnables import RunnableConfig
from langgraph.types import StreamWriter

from app.graph.state import ChatGraphState

logger = logging.getLogger(__name__)


async def retrieve_knowledge(state: ChatGraphState, config: RunnableConfig,
                             writer: StreamWriter) -> dict:
    """检索节点:resolved_question 交 query_faq(ch04 工具本体),出参 JSON 取 results。

    有证据 → writer 发一次 sources 事件(items 即证据全集,前端角标 [n] 引用与
    Agent 侧同源)+ 返回 {"evidence": results};query_faq 缺席/调用抛错/出参 JSON 坏
    一律降级 {"evidence": []}——绝不向图抛异常(预处理节点同款纪律),空证据由闸
    拦去兜底话术,宁拒答不炸图。
    """
    configurable = config["configurable"]
    thread_id = configurable.get("thread_id")
    query_faq = configurable["toolkit"].query_faq
    results: list[dict] = []
    if query_faq is not None:
        try:
            raw = await query_faq.ainvoke(
                {"keyword": state["resolved_question"], "category": ""})
            results = json.loads(raw).get("results") or []
        except Exception:  # noqa: BLE001 —— 工具挂/RerankInvalidError/出参坏都降级,不炸图
            logger.warning("[node:retrieve_knowledge] query_faq 调用/出参异常,证据置空",
                           exc_info=True)
            results = []
        if results:   # 空证据不发空 sources 事件(零召回/低分闸在 ch04 工具内已落池)
            writer({"type": "sources", "conversation_id": thread_id, "items": results})
    scores = [e.get("score") for e in results
              if isinstance(e, dict) and isinstance(e.get("score"), (int, float))]
    logger.info("[node:retrieve_knowledge] n_evidence=%s top1_score=%s thread_id=%s",
                len(results), max(scores) if scores else "-", thread_id)
    return {"evidence": results}


async def confidence_gate(state: ChatGraphState) -> dict:
    """置信度闸(最简):证据非空即过。零召回/低分在 ch04 query_faq 内已落池并回
    空结果,这里只看空不空;evidence 为 None(未检索)同样拦,宁拒答不乱答。"""
    return {"evidence_ok": bool(state["evidence"])}


def gate_route(state: ChatGraphState) -> str:
    """条件边路由函数:闸过了进 Agent 带证据作答,没过去兜底话术(不进 Agent);
    evidence_ok 缺失(None/未跑闸)一律拦——缺裁决按最坏情况处理。"""
    return "agent" if state.get("evidence_ok") else "fallback_reply"
