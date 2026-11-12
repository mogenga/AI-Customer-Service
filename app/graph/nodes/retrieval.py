# app/graph/nodes/retrieval.py
"""知识路两件:检索节点 retrieve_knowledge(工厂 make_retrieve_knowledge)、置信度闸
confidence_gate(附条件边路由 gate_route)。复用 ch04 检索器与检索闸,本章零检索逻辑
重写——节点只是程序化调用 query_faq 工具本体(ch04 make_query_faq 产物),改写/检索/
落池全在工具内继承。

ch09 起闸从「证据非空即过」升级为证据置信度判定(spec D10,闸位不动:检索之后、
进 Agent 之前):证据空仍交给 ch04 工具内已做的落池,闸不重复落;非空则按
compute_evidence_confidence 算 0-1 分,低于 Settings.evidence_confidence_threshold
即调 low_conf_sink 落池(source=retrieval_low_conf,带分数/阈值/信号明细/召回快照),
拦截仍由 fallback_reply 回固定兜底话术,不进 Agent。

依赖取用沿全章约定:config: RunnableConfig 由 LangGraph 注入,configurable 里拿
Toolkit 与 thread_id;writer: StreamWriter 由 LangGraph 注入(单参 callable),
单测直接传 list.append 收集。Settings 经工厂闭包注入(make_agent_node/make_tools_node
同款闭包模式)——faq_tool_timeout_seconds 是 query_faq 整段外呼预算(改写 LLM+embed+
hybrid+rerank 多次外呼),asyncio.wait_for 到点即降级,上游抖动不再挂死整轮。
confidence_gate 直挂为图节点、无工厂闭包,阈值经 config 里的 Settings 取(build_graph
编译时 `.with_config({"configurable": {"settings": settings}})` 注入,单测注入即封闭、
不读 .env;直调闸的单测 config 无 settings 时落回 get_settings())。
"""
import asyncio
import json
import logging

from langchain_core.runnables import RunnableConfig
from langgraph.types import StreamWriter

from app.core.config import Settings, get_settings
from app.graph.state import ChatGraphState
from app.services.evidence_confidence import compute_evidence_confidence, snapshot_evidence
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
                    # config 透传(LangChain 回调记 tool span);无 callbacks 时语义 no-op
                    query_faq.ainvoke({"keyword": state["resolved_question"], "category": ""},
                                      config=config),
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


async def confidence_gate(state: ChatGraphState, config: RunnableConfig) -> dict:
    """证据置信度闸(ch09,spec D10):三分支裁决,闸位不动(检索之后、进 Agent 之前)。

    1. evidence 空/None:工具级闸(ch04 query_faq 内)已对零召回/低分落过池,这里
       **不重复落**——evidence_pooled 原样沿用检索节点从 hint 解析的结论(本项目里
       它只表示「这一路确实落过池」,fallback_reply 的 low_conf 帧靠它);evidence_confidence
       置 None(没算分)。
    2. confidence ≥ 阈值:放行 {"evidence_ok": True, "evidence_pooled": False}。
    3. confidence < 阈值:落池后拒答。source=retrieval_low_conf(reason 写
       `evidence_confidence=<score> < <τ>` + 信号明细 JSON,ensure_ascii=False),
       raw_question 取检索问法(消解后才有上下文,与工具闸的 keyword 同栏),
       original_question 取用户原话,retrieved_chunks 取按排名 n 升序的 Top5 快照;
       conversation_id 取 config 注入的 thread_id。
       返回 evidence_pooled=True 仅当 sink 回报行确已入库(sink 返回 True);没 sink
       (sink None)、sink 返回 False(其 best-effort 吞掉了插入失败)或调用抛错都
       记 False——以上情况都照常拒答,绝不因旁路失败放行,也绝不向用户谎报「已入池」。

    阈值取 config 里的 Settings(build_graph 编译时经 .with_config 注入,单测封闭不读
    .env);直接单测闸时 config 无 settings → 落回 get_settings()。
    """
    evidence = state.get("evidence")
    if not evidence:   # 空证据:工具内已落池,闸不再落(evidence_pooled 沿用检索节点结论)
        return {"evidence_ok": False, "evidence_pooled": state.get("evidence_pooled"),
                "evidence_confidence": None}

    configurable = config.get("configurable") or {}
    score, signals = compute_evidence_confidence(evidence)
    threshold = (configurable.get("settings") or get_settings()).evidence_confidence_threshold
    if score >= threshold:
        logger.info("[node:confidence_gate] pass confidence=%.3f >= %.3f n=%s",
                    score, threshold, len(evidence))
        return {"evidence_ok": True, "evidence_pooled": False, "evidence_confidence": score}

    pooled = False
    toolkit = configurable.get("toolkit")
    sink = getattr(toolkit, "low_conf_sink", None)
    if sink is not None:
        reason = (f"evidence_confidence={score:.3f} < {threshold} "
                  f"signals={json.dumps(signals, ensure_ascii=False)}")
        # raw_question 用检索问法(工具闸同栏是 keyword);消解后的问法才有上下文,
        # 标准化/查重有据可依;用户原话另经 original_question 落栏
        raw_question = state.get("resolved_question") or state.get("user_message") or ""
        try:
            # sink 返回 bool(I1):True 才代表行确已入库;best-effort 吞掉的失败是 False
            pooled = bool(await sink(raw_question, "retrieval_low_conf", reason,
                                     configurable.get("thread_id"),
                                     original_question=state.get("user_message"),
                                     retrieved_chunks=snapshot_evidence(evidence)))
        except Exception:   # noqa: BLE001 — 落池是旁路,失败只降 flag 不拦拒答
            logger.warning("[node:confidence_gate] 落池失败(不影响拒答) thread_id=%s",
                           configurable.get("thread_id"), exc_info=True)
    logger.info("[node:confidence_gate] blocked confidence=%.3f < %.3f pooled=%s n=%s",
                score, threshold, pooled, len(evidence))
    return {"evidence_ok": False, "evidence_pooled": pooled, "evidence_confidence": score}


def gate_route(state: ChatGraphState) -> str:
    """条件边路由函数:闸过了进 Agent 带证据作答,没过去兜底话术(不进 Agent);
    evidence_ok 缺失(None/未跑闸)一律拦——缺裁决按最坏情况处理。"""
    return "agent" if state.get("evidence_ok") else "fallback_reply"
