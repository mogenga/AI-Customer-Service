# app/graph/nodes/after_sales.py
"""售后确定性子流程:槽位判定 / 取单 / 订单卡片 interrupt / 取消出口 + 两条路由函数。

槽位规则(确定性,spec §3/§12;边界问法可能误判,规则集中在此便于日后替换):
  1. resolved_question 或 user_message 含 4-20 位订单号 → order + 该单号。排除日期/时间/
     金额形态:紧邻 `- : .` 的数字段(2026-10-16、08:45、¥599.00)与货币符号后的数字不
     算单号;「订单号:1002」不受影响(冒号前不是数字);
  2. 否则「售后词(退/换/售后/维修/退款/退货)且(指代词 这个/这件/这单/它/该订单/此单
     或行动短语)」→ order;单号取历史消息里最近出现的一个,历史没有 → order + None
     (由 after_sales_pick_order 弹订单卡片让用户点选)。「它」带词边界,「其它」不误命中;
  3. 其余 → policy(纯政策问法走普通知识路,如「退货政策是什么」)。
行动短语须「我要/我想/帮我/申请」+ 售后动词**紧邻**才算 order:「我想退货」「申请退款」
是行动意图;「我想咨询一下退货政策」「怎么申请退货」是问政策/流程,按 policy 处理。
只有售后词、既无指代也无行动短语的「退款要多久到账」同样 policy。

取单:make_after_sales_fetch_order 闭包注入工具列表与 Settings,经 ToolRegistry(同款
超时/重试/异常兜底,execute 永不抛)调 query_order;成功且出参不是 {"error": ...} →
order_data + order_lookup_ok=True,其余(未知单号/工具抛错/缺工具/坏 JSON/无单号)一律
order_lookup_ok=False——绝不向图抛异常(spec §9)。

订单卡片:after_sales_pick_order 调 langgraph.types.interrupt,items 取
config["configurable"]["toolkit"].order_options。**interrupt 前不得 writer / 返回消息**:
resume 时节点从头重跑,interrupt 前发出的事件会重放(订单卡片出两次,spec §3 探针);
卡片由服务层从 updates 流的 __interrupt__ 翻译成 SSE。模块级 `_interrupt = interrupt`
是测试注入口(monkeypatch 本模块符号,不污染 langgraph 本体)。resume 防御:
{"order_id": 非空} → 回填;其余(含 cancelled/garbage/空单号)一律按取消处理,绝不猜单。

取消出口 after_sales_cancel_reply 走固定话术 AFTER_SALES_CANCEL_REPLY,消息落库分工与
replies.py 一致(messages 与 turn_messages 双写)。
"""
import json
import logging
import re

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.types import StreamWriter, interrupt

from app.core.config import Settings
from app.graph.prompts import AFTER_SALES_CANCEL_REPLY
from app.graph.state import ChatGraphState, Toolkit
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

# 订单号:4-20 位数字。三条 lookaround:
#   (?<!\d)/(?!\d)      不从 21+ 位数字串里截出前 20 位假单号
#   分隔符一侧是数字     日期/时间/金额片段不算单号(2026-10-16、2026/10/16、08:45、599.00)
#   货币符号后不算       「金额 ¥1234」这类无小数金额也不当单号
# 注意「订单号:1002」不受影响:冒号前不是数字,不属于日期/时间形态
_ORDER_ID_RE = re.compile(
    r"(?<![\d¥￥$€])"
    r"(?<!\d[-:/.])"
    r"(\d{4,20})"
    r"(?!\d)"
    r"(?![-:/.]\d)"
    r"(?!\s*[年月日])"
)

# 指代词(指向前文某笔订单);「它」用词边界:排除「其它」里的「它」
_ANAPHORA_RE = re.compile(r"这个|这件|这单|(?<!其)它|该订单|此单")
# 售后动词/名词(退款退货 + 维修/换货等售后诉求)
_AFTER_SALES_WORDS = ("退", "换", "售后", "维修", "退款", "退货")
# 行动短语:第一人称行动 + 紧邻售后动词才算「要对某一单动手」——
# 「我想退货」「帮我换货」「申请退款」→ order;「我想咨询一下退货政策」因不紧邻 → policy;
# 「怎么申请退货」是问流程,前置疑问词的「申请」不算行动 → policy
_ACTION_RE = re.compile(
    r"(?<!怎么)(?<!如何)(?<!怎样)(?<!咋)"
    r"(?:我要|我想|帮我|申请)"
    r"(?:退货|退款|换货|维修|退|换)"
)

# interrupt 的模块级间接引用:测试 monkeypatch after_sales_mod._interrupt 注入 fake
_interrupt = interrupt


def _extract_order_id(text: object) -> str | None:
    """从一段文本抽首个订单号;非字符串/无命中 → None。"""
    if not isinstance(text, str):
        return None
    match = _ORDER_ID_RE.search(text)
    return match.group(1) if match else None


def _recent_order_id(messages: list[BaseMessage]) -> str | None:
    """历史里最近出现的订单号:消息从新到旧扫,同一条内取最左(最先出现)的命中。"""
    for message in reversed(messages):
        found = _extract_order_id(getattr(message, "content", None))
        if found is not None:
            return found
    return None


def _is_order_related(text: str) -> bool:
    """售后语境下是否「针对具体订单」:售后词 + (指代词 或 行动短语)。

    例:「这个能退吗」「我想退货」→ True;「退货政策是什么」「退款要多久到账」→ False
    (无指代、无行动短语,按政策问法走知识路)。"""
    if not any(word in text for word in _AFTER_SALES_WORDS):
        return False
    return bool(_ANAPHORA_RE.search(text) or _ACTION_RE.search(text))


def after_sales_slot(state: ChatGraphState) -> dict:
    """槽位判定(spec §3):产出 after_sales_scope 与 order_id 两键。

    规则详见模块 docstring:显式单号(消解问法优先,再看原话)→ order;否则售后语境下
    的指代/行动问法 → order,单号取历史最近订单号(可为 None → 弹卡片);其余 → policy。
    order_id 每次整键覆盖:policy 分支显式置 None,不残留上一轮的旧单号。
    """
    resolved = state.get("resolved_question") or ""
    user_message = state.get("user_message") or ""

    order_id = _extract_order_id(resolved) or _extract_order_id(user_message)
    if order_id is not None:
        logger.info("[node:after_sales_slot] scope=order order_id=%s", order_id)
        return {"after_sales_scope": "order", "order_id": order_id}

    # 售后语境按「消解问法 or 原话」判定:任一侧带指代/行动短语即算针对具体订单
    if _is_order_related(resolved) or _is_order_related(user_message):
        order_id = _recent_order_id(list(state.get("messages") or []))
        logger.info("[node:after_sales_slot] scope=order order_id=%s (历史线索=%s)",
                    order_id, order_id is not None)
        return {"after_sales_scope": "order", "order_id": order_id}

    logger.info("[node:after_sales_slot] scope=policy")
    return {"after_sales_scope": "policy", "order_id": None}


def route_after_slot(state: ChatGraphState) -> str:
    """条件边:order 有单号 → 取单;order 无单号 → 订单卡片;其余 → 普通知识路。"""
    if state.get("after_sales_scope") != "order":
        return "retrieve_knowledge"
    return "after_sales_fetch_order" if state.get("order_id") else "after_sales_pick_order"


def make_after_sales_fetch_order(tools: list[BaseTool], settings: Settings):
    """取单节点工厂(闭包注入工具列表与 Settings):调 query_order,返回订单数据。

    ToolRegistry.execute 永不抛(超时/重试/异常兜成错误 JSON ToolMessage);节点侧再兜
    一层:ok=False、出参带 "error"(未知单号 order_not_found)、坏 JSON、缺 order_id 一律
    order_lookup_ok=False,由售后 Agent 如实说明(spec §9),绝不猜单/编造。
    """
    registry = ToolRegistry(tools, settings.tool_timeout_seconds,
                            settings.tool_max_retries, settings.tool_retry_delay_seconds)

    async def after_sales_fetch_order(state: ChatGraphState) -> dict:
        order_id = state.get("order_id")
        if not order_id:
            logger.info("[node:after_sales_fetch_order] order_id=%s ok=False (无单号)", order_id)
            return {"order_data": None, "order_lookup_ok": False}

        tool_message, ok = await registry.execute({
            "name": "query_order", "args": {"order_id": order_id}, "id": "fetch_order"})
        order_data: dict | None = None
        lookup_ok = False
        if ok:
            try:
                parsed = json.loads(tool_message.content)
            except (json.JSONDecodeError, TypeError):
                parsed = None
            if isinstance(parsed, dict) and "error" not in parsed:
                order_data, lookup_ok = parsed, True
        logger.info("[node:after_sales_fetch_order] order_id=%s ok=%s", order_id, lookup_ok)
        return {"order_data": order_data, "order_lookup_ok": lookup_ok}

    return after_sales_fetch_order


def after_sales_pick_order(state: ChatGraphState, config: RunnableConfig) -> dict:
    """订单卡片:interrupt 挂起等用户点选,resume 后回填单号或标记取消。

    硬约束(spec §3 探针):interrupt 前不发任何 writer 事件、不返回消息——resume 时节点
    从头重跑,提前发出的事件会重放;卡片由服务层从 __interrupt__ 翻译成 SSE。故本节点
    只接 state/config 两个参数(无 writer),返回值只有状态键。

    resume 契约:{"order_id": 非空} → 回填(数字归一成字符串);其余(取消/垃圾值/空单号)
    一律 after_sales_cancelled=True——绝不拿不可信的 resume 值去查单。
    """
    configurable = config.get("configurable") or {}
    toolkit: Toolkit | None = configurable.get("toolkit")
    items = list(getattr(toolkit, "order_options", None) or [])

    resume = _interrupt({"type": "order_options", "items": items})
    logger.info("[node:after_sales_pick_order] resumed=%s", resume)

    if isinstance(resume, dict):
        order_id = resume.get("order_id")
        if order_id not in (None, ""):
            return {"order_id": str(order_id), "order_lookup_ok": None,
                    "after_sales_cancelled": False}
    return {"after_sales_cancelled": True}


def route_after_pick(state: ChatGraphState) -> str:
    """条件边:取消 → 固定话术出口;否则拿着回填单号去取单。"""
    return "after_sales_cancel_reply" if state.get("after_sales_cancelled") else "after_sales_fetch_order"


async def after_sales_cancel_reply(state: ChatGraphState, writer: StreamWriter) -> dict:
    """取消出口:固定话术一帧流完(不进 LLM),消息双写(同 replies.py 分工)。"""
    writer({"type": "reply", "text": AFTER_SALES_CANCEL_REPLY, "kind": "after_sales_cancelled"})
    return {
        "reply_text": AFTER_SALES_CANCEL_REPLY,
        "messages": [AIMessage(content=AFTER_SALES_CANCEL_REPLY)],
        "turn_messages": [AIMessage(content=AFTER_SALES_CANCEL_REPLY)],
    }
