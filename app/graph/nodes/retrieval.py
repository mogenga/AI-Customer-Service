# app/graph/nodes/retrieval.py
"""知识路两件:检索节点 retrieve_knowledge(工厂 make_retrieve_knowledge)、置信度闸
confidence_gate(附条件边路由 gate_route)。复用 ch04 检索器与检索闸,本章零检索逻辑
重写——节点只是程序化调用 query_faq 工具本体(ch04 make_query_faq 产物),改写/检索/
落池全在工具内继承;闸做最简判定(证据非空即过),零召回/低分在 ch04 工具内已落池,
这里只看空不空,拦截交给 fallback_reply 节点回固定兜底话术,不进 Agent。

依赖取用沿全章约定:config: RunnableConfig 由 LangGraph 注入,configurable 里拿
Toolkit 与 thread_id;writer: StreamWriter 由 LangGraph 注入(单参 callable),
单测直接传 list.append 收集。Settings 经工厂闭包注入(make_agent_node/make_tools_node
同款闭包模式)——faq_tool_timeout_seconds 是 query_faq 整段外呼预算(改写 LLM+embed+
hybrid+rerank 多次外呼),asyncio.wait_for 到点即降级,上游抖动不再挂死整轮。
"""
import asyncio
import json
import logging

from langchain_core.runnables import RunnableConfig
from langgraph.types import StreamWriter

from app.core.config import Settings
from app.graph.state import ChatGraphState
from app.tools.knowledge import _HINT_GATE

logger = logging.getLogger(__name__)


def cap_evidence(results: list[dict], top_k: int) -> list[dict]:
    """证据按排名键 n 截 top K,并保留输入数组的相对顺序(D13;知识路与售后路共用)。

    为什么不能直接 `results[:top_k]`:工具出参是 _format_results 的 interleave 首尾序
    (`[1, *range(3,k+1), 2]`,lost-in-the-middle 缓解),第 2 名在数组末尾、位置 i ≠ 排名
    n——按位置切会把第 2 名丢掉而放进第 6 名。按 n 选:保留所有排名 ≤ K 的条目,数组
    顺序原样(仍是首尾交错,前端角标 [n] 语义不变)。

    - 缺 n(非真工具出参的通用 fake)按位置兜底:视为排名 0(不因缺键丢证据),再由
      末尾 [:top_k] 按位置截总量——纯位置语义与旧行为一致;
    - 非 dict 条目丢弃(防御坏出参);top_k ≤ 0 返回空(预算禁用证据,不误放行)。
    """
    if top_k <= 0:
        return []
    kept = [e for e in results
            if isinstance(e, dict) and (e.get("n") if isinstance(e.get("n"), int) else 0) <= top_k]
    return kept[:top_k]


def make_retrieve_knowledge(settings: Settings):
    """检索节点工厂(闭包注入 Settings);图内节点名 retrieve_knowledge 保持不变。"""

    async def retrieve_knowledge(state: ChatGraphState, config: RunnableConfig,
                                 writer: StreamWriter) -> dict:
        """检索节点:resolved_question 交 query_faq(ch04 工具本体),出参 JSON 取 results。

        有证据 → writer 发一次 sources 事件(items 即证据全集,前端角标 [n] 引用与
        Agent 侧同源)+ 返回 {"evidence": results};结果先按排名键 n 截 rerank_top_k
        (D13:faq_top_k 管召回、rerank_top_k 管进上下文与前端 sources;出参是交错序,
        按位置切会丢第 2 名,故走 cap_evidence;截在发事件之前,两路同源);
        query_faq 缺席/调用抛错/超时/出参
        JSON 坏一律降级 {"evidence": []}——绝不向图抛异常(预处理节点同款纪律),空证据
        由闸拦去兜底话术,宁拒答不炸图。

        evidence_pooled:证据空时「是否确已在检索闸落池」的唯一事实源。出参 hint 与
        ch04 落池分支逐字同源(_HINT_GATE 即落池 hint;_HINT_MISS 是空关键词的不落池
        守卫),异常/None/非闸 hint 一律 False;有证据时恒 False。fallback_reply 只在此
        为真时发 low_conf 帧——后两源没落池,谎报「已入池」会误导用户。
        """
        configurable = config["configurable"]
        thread_id = configurable.get("thread_id")
        query_faq = configurable["toolkit"].query_faq
        results: list[dict] = []
        hint: str | None = None
        if query_faq is not None:
            try:
                raw = await asyncio.wait_for(   # 整段外呼预算,到点 TimeoutError 走下面降级
                    query_faq.ainvoke({"keyword": state["resolved_question"], "category": ""}),
                    settings.faq_tool_timeout_seconds)
                payload = json.loads(raw)
                results = payload.get("results") or []
                # ch07 D13:faq_top_k 管召回(工具内),rerank_top_k 管进上下文与前端
                # sources——按排名键 n 截(出参是交错序,按位置切会丢第 2 名,见
                # cap_evidence),证据与 sources 与 Agent 看到的同源同步缩。
                results = cap_evidence(results, settings.rerank_top_k)
                hint = payload.get("hint")
            except Exception:  # noqa: BLE001 —— 工具挂/超时/RerankInvalidError/出参坏都降级,不炸图
                logger.warning("[node:retrieve_knowledge] query_faq 调用/出参异常或超时"
                               "(>%ss),证据置空", settings.faq_tool_timeout_seconds,
                               exc_info=True)
                results = []
        evidence_pooled = False
        if results:   # 空证据不发空 sources 事件(零召回/低分闸在 ch04 工具内已落池)
            writer({"type": "sources", "conversation_id": thread_id, "items": results})
        else:
            evidence_pooled = hint == _HINT_GATE   # 只有闸拦这一源真落了池
        scores = [e.get("score") for e in results
                  if isinstance(e, dict) and isinstance(e.get("score"), (int, float))]
        logger.info("[node:retrieve_knowledge] n_evidence=%s top1_score=%s pooled=%s thread_id=%s",
                    len(results), max(scores) if scores else "-", evidence_pooled, thread_id)
        return {"evidence": results, "evidence_pooled": evidence_pooled}

    return retrieve_knowledge


async def confidence_gate(state: ChatGraphState) -> dict:
    """置信度闸(最简):证据非空即过。零召回/低分在 ch04 query_faq 内已落池并回
    空结果,这里只看空不空;evidence 为 None(未检索)同样拦,宁拒答不乱答。"""
    return {"evidence_ok": bool(state["evidence"])}


def gate_route(state: ChatGraphState) -> str:
    """条件边路由函数:闸过了进 Agent 带证据作答,没过去兜底话术(不进 Agent);
    evidence_ok 缺失(None/未跑闸)一律拦——缺裁决按最坏情况处理。"""
    return "agent" if state.get("evidence_ok") else "fallback_reply"
