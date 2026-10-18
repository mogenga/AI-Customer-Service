# app/graph/nodes/preprocess.py
"""图的预处理三件:START 后第一站 resolve_ctx、第二站 classify_intent,
以及条件边路由函数 route_by_intent(不是节点,组装任务拿它连 conditional edge)。

resolve_ctx——指代消解:缺省形态原样透传(无 LLM/单测);make_resolve_ctx 闭包注入
LLM 后,结合最近 6 条历史把「它能退吗」补全成独立问法。消解是增益不是闸门:
失败/超时/坏 JSON/空字段一律回退用户原话,绝不向图抛异常;
classify_intent——LLM 出七类 JSON,容错解析(整串 loads 失败再抽首个平衡 {...} 块),
非法/超类目/LLM 抛异常一律兜底「商品咨询」走知识路:知识路有证据闸,答不上会拒答,
宁多检索不乱路由,绝不向图抛异常;
route_by_intent——查 ROUTE_NODES 定下一站,缺路由兜底知识路。
"""
import asyncio
import json
import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.graph.prompts import INTENT_SYSTEM_PROMPT, RESOLVE_SYSTEM_PROMPT
from app.graph.state import INTENT_ROUTES, ROUTE_NODES, ChatGraphState

logger = logging.getLogger(__name__)

# 解析失败/超类目/LLM 挂掉的统一去处
_FALLBACK_INTENT = "商品咨询"

# 进 prompt 的历史按角色渲染(客服图景里就两方,其余消息类型(工具等)归到客服侧)
_ROLE_NAMES: dict[type, str] = {HumanMessage: "用户", AIMessage: "客服"}


async def resolve_ctx(state: ChatGraphState) -> dict:
    """指代消解(缺省透传):resolved_question 原样取 user_message,
    并把本轮 HumanMessage 追加进 turn_messages(落历史用)。"""
    user_message = state["user_message"]
    return {
        "resolved_question": user_message,
        "turn_messages": [HumanMessage(content=user_message)],
    }


def make_resolve_ctx(llm: BaseChatModel, *, timeout: float):
    """指代消解节点(闭包注入 LLM):结合最近 6 条历史改写本轮问法。

    消解只是增益不是闸门——LLM 失败/超时/坏 JSON/空字段一律回退用户原话,
    绝不向图抛异常。timeout 是单次 LLM 外呼预算(装配层给 preprocess_timeout_seconds),
    到点即降级,上游抖动不挂死整轮。
    """

    async def resolve_ctx_llm(state: ChatGraphState) -> dict:
        user_message = state["user_message"]
        resolved = user_message
        raw = ""
        try:
            response = await asyncio.wait_for(llm.ainvoke(_build_resolve_input(state)), timeout)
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


def make_classify_intent(llm: BaseChatModel):
    """意图识别节点(闭包注入 LLM):prompt 组装 + 七类 JSON 容错解析 + 兜底。

    闭包形态与 make_query_faq 同款——LLM 由装配任务注入,单测喂 RunnableLambda fake。
    """

    async def classify_intent(state: ChatGraphState) -> dict:
        prompt = _build_intent_input(state)
        intent = None
        try:
            response = await llm.ainvoke(prompt)
            intent = _parse_intent(_response_text(response))
        except Exception:  # noqa: BLE001 —— LLM 挂了绝不向图抛,兜底继续走
            logger.warning("[node:classify_intent] LLM 调用失败,兜底 %s",
                           _FALLBACK_INTENT, exc_info=True)
        if intent is None:
            intent = _FALLBACK_INTENT
        route = INTENT_ROUTES[intent]
        logger.info("[node:classify_intent] intent=%s route=%s", intent, route)
        return {"intent": intent, "route": route}

    return classify_intent


def route_by_intent(state: ChatGraphState) -> str:
    """条件边路由函数:按 route 标签查表定下一站;缺路由兜底知识路。"""
    return ROUTE_NODES[state.get("route") or "knowledge"]


def _build_resolve_input(state: ChatGraphState) -> list[BaseMessage]:
    """指代消解 prompt 组装:系统提示 + 最近 6 条历史(角色: 内容 文本行)+ 本轮原话;
    历史为空就不加历史段。给真模型的是标准消息列表,给 fake 的是同一种输入。"""
    history = list(state.get("messages") or [])[-6:]
    parts: list[str] = []
    if history:
        lines = [f"{_ROLE_NAMES.get(type(m), '客服')}: {m.content}" for m in history]
        parts.append("最近对话:\n" + "\n".join(lines))
    parts.append(f"用户本轮消息:{state.get('user_message') or ''}")
    return [SystemMessage(content=RESOLVE_SYSTEM_PROMPT), HumanMessage(content="\n\n".join(parts))]


def _build_intent_input(state: ChatGraphState) -> list[BaseMessage]:
    """意图 prompt 组装:系统提示 + 最近 4 条历史(角色: 内容 文本行)+ 本轮原话;
    历史为空就不加历史段,给真模型的是标准消息列表,给 fake 的是同一种输入。"""
    history = list(state.get("messages") or [])[-4:]
    parts: list[str] = []
    if history:
        lines = [f"{_ROLE_NAMES.get(type(m), '客服')}: {m.content}" for m in history]
        parts.append("最近对话:\n" + "\n".join(lines))
    parts.append(f"用户本轮消息:{state.get('user_message') or ''}")
    return [SystemMessage(content=INTENT_SYSTEM_PROMPT), HumanMessage(content="\n\n".join(parts))]


def _parse_intent(raw: str) -> str | None:
    """容错解析:先整串 json.loads,失败再抽首个平衡 {...} 块重试;
    intent 键不在七类路由表里视同没识别出来,返回 None(调用侧兜底)。"""
    parsed = None
    try:
        parsed = json.loads(raw.strip())
    except json.JSONDecodeError:
        parsed = _first_json_block(raw)
    if isinstance(parsed, dict):
        intent = parsed.get("intent")
        if intent in INTENT_ROUTES:
            return intent
    return None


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
