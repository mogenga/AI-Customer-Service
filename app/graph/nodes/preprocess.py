# app/graph/nodes/preprocess.py
"""图的预处理三件:START 后第一站 assemble_ctx(组装任务)、第二站 resolve_ctx、
第三站 classify_intent,以及条件边路由函数 route_by_intent(不是节点,组装任务拿它
连 conditional edge)。

历史契约(ch07 起):prompt 的历史改吃组装产物——滑窗只切 assemble_ctx 产的
model_history(messages 键退役,预处理不再读);ctx_summary 非空时「早期对话梗概」
段置顶进 prompt(不占滑窗额度,窗口只切 model_history)。
history_ctx 留痕(D10):两种 resolve 形态(透传/LLM)每轮各打一行
[ctx:history_ctx](摘要行 + 滑窗逐条 = prompt 历史段原文,log == prompt)——
resolve 每轮必跑,这是闲聊/投诉/兜底轮的可观测根;classify_intent 不重复打。

resolve_ctx——指代消解:缺省形态原样透传(无 LLM/单测);make_resolve_ctx 闭包注入
LLM 后,结合最近 6 条历史把「它能退吗」补全成独立问法。消解是增益不是闸门:
失败/超时/坏 JSON/空字段一律回退用户原话,绝不向图抛异常;
classify_intent——LLM 出八类 JSON(强制 {"intent", "confidence"} 双字段),容错解析
(整串 loads 失败再抽首个平衡 {...} 块)。可选小模型先判:置信度达到阈值才采用,
否则/异常/解析失败升级大模型重判;大模型也失败(含缺 confidence)则兜底「其他」+
confidence 0.0 走知识路——知识路有证据闸,答不上会拒答,宁多检索不乱路由,
绝不向图抛异常;判出意图后调 observability.tag_intent 打 trace 标签(ch09,未配置
Langfuse 时纯 no-op,异常只 WARN 不入图);
route_by_intent——查 ROUTE_NODES 定下一站,缺路由兜底知识路。
"""
import asyncio
import json
import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from app.core.observability import tag_intent
from app.graph.prompts import INTENT_SYSTEM_PROMPT, RESOLVE_SYSTEM_PROMPT
from app.graph.state import INTENT_ROUTES, ROUTE_NODES, ChatGraphState

logger = logging.getLogger(__name__)

# 解析失败/超类目/LLM 挂掉的统一去处(ch06 起由「商品咨询」改为第八类「其他」)
_FALLBACK_INTENT = "其他"
# 进 prompt 的历史窗口:消解要补全指代,窗口长些;意图只看最近语境,窗口短些
_RESOLVE_HISTORY_WINDOW = 6
_INTENT_HISTORY_WINDOW = 4

# 进 prompt 的历史按角色渲染(客服图景里就两方,其余消息类型(工具等)归到客服侧)
_ROLE_NAMES: dict[type, str] = {HumanMessage: "用户", AIMessage: "客服"}


async def resolve_ctx(state: ChatGraphState, config: RunnableConfig) -> dict:
    """指代消解(缺省透传):resolved_question 原样取 user_message,
    并把本轮 HumanMessage 追加进 turn_messages(落历史用)。
    config 由 LangGraph 注入,这里只取 thread_id 打 history_ctx 观测行(D10:
    透传形态也每轮必打,闲聊/兜底轮才有观测根)。"""
    _log_history_ctx(state, config)
    user_message = state["user_message"]
    return {
        "resolved_question": user_message,
        "turn_messages": [HumanMessage(content=user_message)],
    }


def make_resolve_ctx(llm: BaseChatModel, *, timeout: float):
    """指代消解节点(闭包注入 LLM):结合最近 6 条历史改写本轮问法。

    历史来自组装产物 model_history(滑窗)+ ctx_summary(梗概置顶,不占窗),
    并每轮打一行 [ctx:history_ctx](D10,log == prompt 历史段原文)。
    消解只是增益不是闸门——LLM 失败/超时/坏 JSON/空字段一律回退用户原话,
    绝不向图抛异常。timeout 是单次 LLM 外呼预算(装配层给 preprocess_timeout_seconds),
    到点即降级,上游抖动不挂死整轮。
    """

    async def resolve_ctx_llm(state: ChatGraphState, config: RunnableConfig) -> dict:
        user_message = state["user_message"]
        prompt = _build_prompt_input(state, RESOLVE_SYSTEM_PROMPT, _RESOLVE_HISTORY_WINDOW)
        _log_history_ctx(state, config)   # D10:紧随 prompt 组装,行文与历史段逐字一致
        resolved = user_message
        raw = ""
        try:
            response = await asyncio.wait_for(llm.ainvoke(prompt), timeout)
            raw = _response_text(response)
            parsed = _first_json_block(raw)
            candidate = parsed.get("resolved_question") if isinstance(parsed, dict) else None
            if isinstance(candidate, str) and candidate.strip():
                resolved = candidate.strip()
        except Exception:  # noqa: BLE001 —— 超时/上游挂都回退原话,不炸图
            logger.warning("[node:resolve_ctx] LLM 调用失败或超时(>%ss),回退用户原话",
                           timeout, exc_info=True)
        logger.info("[node:resolve_ctx] raw=%s resolved=%s", raw, resolved)
        return {
            "resolved_question": resolved,
            "turn_messages": [HumanMessage(content=user_message)],
        }

    return resolve_ctx_llm


def make_classify_intent(llm: BaseChatModel, *, small_llm: BaseChatModel | None = None,
                         escalation_threshold: float = 0.6, timeout: float = 15.0):
    """意图识别节点(闭包注入 LLM):八类 + confidence,可选小模型先判、低置信升级大模型。

    闭包形态与 make_query_faq 同款——LLM 由装配任务注入,单测喂 RunnableLambda fake。
    升级规则:小模型给出合法结果且 confidence >= escalation_threshold 才采用;
    低置信/解析失败/超时/异常都升级大模型重判。大模型同样失败(含缺 confidence,
    强制 JSON 契约)则兜底「其他」+ 0.0。每次外呼都受 timeout 约束。
    """

    async def classify_intent(state: ChatGraphState) -> dict:
        prompt = _build_prompt_input(state, INTENT_SYSTEM_PROMPT, _INTENT_HISTORY_WINDOW)
        escalated = False
        parsed = None
        if small_llm is not None:
            parsed = await _classify_once(small_llm, prompt, timeout, "小模型")
            if parsed is None or parsed[1] < escalation_threshold:
                escalated = True    # 小模型没给出可用结果(或不够自信)→ 升级
                parsed = None
        if parsed is None:
            parsed = await _classify_once(llm, prompt, timeout, "大模型")
        if parsed is None:
            parsed = (_FALLBACK_INTENT, 0.0)
        intent, confidence = parsed
        route = INTENT_ROUTES[intent]
        logger.info("[node:classify_intent] intent=%s confidence=%s route=%s escalated=%s",
                    intent, confidence, route, escalated)
        # ch09:意图进当前 trace 的 metadata+tag(Cost Control 按意图分堆);未配置时纯 no-op
        tag_intent(intent, confidence)
        return {"intent": intent, "route": route, "intent_confidence": confidence}

    return classify_intent


def route_by_intent(state: ChatGraphState) -> str:
    """条件边路由函数:按 route 标签查表定下一站;缺路由兜底知识路。"""
    return ROUTE_NODES[state.get("route") or "knowledge"]


def _history_window_lines(state: ChatGraphState, window: int) -> list[str]:
    """历史滑窗渲染,prompt 历史段与 history_ctx 日志共用同一份行(保证 log == prompt)。

    历史源 = 组装产物 model_history(assemble_ctx 产;messages 键退役,不再读)。
    本轮 HumanMessage 在 model_history 尾部,而它单独以「用户本轮消息」行进 prompt,
    尾条恰是本轮原话时先剔除再取最近 window 条;按角色渲染「角色: 内容」文本行。
    """
    history = list(state.get("model_history") or [])
    user_message = state.get("user_message") or ""
    if history and isinstance(history[-1], HumanMessage) and history[-1].content == user_message:
        history = history[:-1]
    history = history[-window:]
    return [f"{_ROLE_NAMES.get(type(m), '客服')}: {m.content}" for m in history]


def _build_prompt_input(state: ChatGraphState, system_prompt: str,
                        window: int) -> list[BaseMessage]:
    """resolve/intent 共用的 prompt 组装:系统提示 + [早期对话梗概段] + 最近 window 条
    历史(角色: 内容文本行)+ 本轮原话;历史为空就不加历史段。

    历史改吃组装产物:滑窗只切 model_history(梗概不占窗);ctx_summary 非空时
    「早期对话梗概」段置顶(在最近对话之前)。给真模型的是标准消息列表,
    给 fake 的是同一种输入。
    """
    lines = _history_window_lines(state, window)
    parts: list[str] = []
    summary = state.get("ctx_summary") or ""
    if summary:
        parts.append("早期对话梗概:\n" + summary)
    if lines:
        parts.append("最近对话:\n" + "\n".join(lines))
    parts.append(f"用户本轮消息:{state.get('user_message') or ''}")
    return [SystemMessage(content=system_prompt), HumanMessage(content="\n\n".join(parts))]


def _log_history_ctx(state: ChatGraphState, config: RunnableConfig | None) -> None:
    """D10 history_ctx 每轮必打(两种 resolve 形态都打):首行摘要位 + 滑窗逐条
    (#k 角色: 内容),行文本 = _build_prompt_input 渲染进 prompt 的历史段原文
    (log == prompt)。resolve 每轮必跑——这是闲聊/投诉/兜底轮的可观测根,
    classify_intent 不重复打。config 由 LangGraph 注入,仅取 thread_id。"""
    summary = state.get("ctx_summary") or ""
    thread_id = ((config or {}).get("configurable") or {}).get("thread_id")
    lines = _history_window_lines(state, _RESOLVE_HISTORY_WINDOW)
    body = "\n".join([f"[ctx:history_ctx] thread={thread_id} summary={summary or '-'}",
                      *[f"#{k} {line}" for k, line in enumerate(lines)]])
    logger.info("%s", body)


async def _classify_once(llm: BaseChatModel, prompt: list[BaseMessage], timeout: float,
                         label: str) -> tuple[str, float] | None:
    """单次意图外呼 + 解析:超时/异常/坏 JSON/缺 confidence 一律 None(交给调用侧升级或兜底)。"""
    try:
        response = await asyncio.wait_for(llm.ainvoke(prompt), timeout)
    except Exception:  # noqa: BLE001 —— 超时/上游挂都返回 None,由调用侧升级,不炸图
        logger.warning("[node:classify_intent] %s调用失败或超时(>%ss)", label, timeout,
                       exc_info=True)
        return None
    raw = _response_text(response)
    parsed = _parse_intent(raw)
    if parsed is None:
        logger.warning("[node:classify_intent] %s输出无法按 JSON 契约解析,raw=%s", label, raw)
    return parsed


def _parse_intent(raw: str) -> tuple[str, float] | None:
    """容错解析:先整串 json.loads,失败再抽首个平衡 {...} 块重试。

    强制 JSON 契约:intent 必须在八类路由表里,confidence 必须是 [0,1] 内的数值
    (bool 不算);缺任一/非法都视同没识别出来,返回 None 由调用侧升级或兜底。
    """
    parsed = None
    try:
        parsed = json.loads(raw.strip())
    except json.JSONDecodeError:
        parsed = _first_json_block(raw)
    if not isinstance(parsed, dict):
        return None
    intent = parsed.get("intent")
    confidence = parsed.get("confidence")
    # 先卡 str:非字符串(如 JSON 数组)不可哈希,直接查表会抛 TypeError
    if not isinstance(intent, str) or intent not in INTENT_ROUTES:
        return None
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return None
    if not 0.0 <= float(confidence) <= 1.0:
        return None
    return intent, float(confidence)


def _first_json_block(text: str) -> dict | None:
    """从自由文本里抽首个花括号平衡的 {...} 块并解析;抽不出/解析不了返回 None。"""
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break  # 这块不是合法 JSON,挪到下一个 { 再试
                    return parsed if isinstance(parsed, dict) else None
        start = text.find("{", start + 1)
    return None


def _response_text(response: object) -> str:
    """LLM 输出归一成文本:真模型回 AIMessage,RunnableLambda fake 直接回字符串。"""
    content = getattr(response, "content", response)
    return content if isinstance(content, str) else str(content)
