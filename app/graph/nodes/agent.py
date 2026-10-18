# app/graph/nodes/agent.py
"""ReAct 主力 Agent 的两节点:agent(图内手绘 ReAct 环的「想」半步)与 tools(「做」半步),
外加条件边路由 route_after_agent 与控制工具 suggest_actions。

环的走法(组装任务连线):agent →(有 tool_calls)→ tools →(回灌)→ agent → … →
(无 tool_calls)→ log_turn。停不下来就烧钱,双停止条件兜底:步数 agent_max_steps /
token agent_max_tokens,判定用累加前的 state 值(即本步已耗);任一触顶只绑
suggest_actions 单工具强制收敛——业务工具全屏蔽,spec §5 的转人工建议仍可达。

工具面(协调裁定):agent 绑 business_tools + suggest_actions,不含 query_faq——知识路
证据由检索节点预取(证据预取架构),agent 不补检索。售后路(ch06,spec §5.4)订单与政策
证据均由子流程预取,业务工具一律不绑,只留 suggest_actions;超限强制收敛同款。
suggest_actions 是控制工具:本体零副作用只回执文本,tools 节点拦截合成 ToolMessage 不真
执行,动作全集 VALID_ACTIONS=(human/ticket/refund) 过滤;无 order_id 时 refund 从
legal 中剔除(退款表单必须带单,不发不可提交的按钮);actions 事件 options 含 refund
时附 order_id(当前子流程订单号,spec §6.1),human/ticket-only 事件形状不变。

自评闸沿 ch04 契约:最终收敛文本(无 tool_calls)以「【无法回答】」开头 → low_conf_sink
落池(best-effort,None 跳过),拒答文本此时已对用户完整流出。token 计量:优先 provider
的 usage_metadata.total_tokens,无计量场景(fake 单测/未回计量)用 tiktoken cl100k 近似,
与 trimmer 同口径。

喂模型前孤儿消毒(R1 评审裁定,移植 ch02 ChatService 同款):断连/异常落在 agent→tools
窗口时,checkpointer 残留「AI(tool_calls) 无回执」半轮,原样回灌给上游会 400 且该会话
每轮复现。每次 LLM 调用前对喂给模型的 messages 副本消毒:合成回执 ToolMessage **就地
插到孤儿 AIMessage 之后**(R2 复审更正:tool 须紧跟带 tool_calls 的 assistant——下轮
HumanMessage 经 add_messages 已排在孤儿之后,补尾得 [..., AI(tc), Human, Tool] 照样
400);只动副本(重建新列表)、不回写、不经 log_turn 落库。
"""
import json
import logging
from datetime import date

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.types import StreamWriter

from app.core.config import Settings
from app.graph.prompts import (
    AGENT_AFTER_SALES_SYSTEM_PROMPT,
    AGENT_BUSINESS_SYSTEM_PROMPT,
    AGENT_KNOWLEDGE_SYSTEM_PROMPT,
    VALID_ACTIONS,
)
from app.graph.state import ChatGraphState, Toolkit
from app.services.trimmer import _default_counter, trim_history
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

SUGGEST_ACTIONS_NAME = "suggest_actions"

# 自评闸拒答标记(System Prompt 逐字约定;沿 ch04 自评闸契约)
_REFUSAL_MARKER = "【无法回答】"

# 孤儿消毒的合成回执正文(断连时合成 cancelled 回执,ch02 ChatService 语义移植)
_CANCELLED_RESULT = json.dumps({"error": "cancelled"}, ensure_ascii=False)


def _sanitize_orphan_tool_calls(messages: list[BaseMessage]) -> list[BaseMessage]:
    """孤儿消毒:AIMessage(tool_calls) 申请了、却没有对应 ToolMessage 的 call id,
    合成回执 **就地插到该条 AIMessage 之后**,返回新列表(原列表零改动、不回写 state)。

    检测语义移植自 ch02 ChatService 的 _orphan_tool_call_ids(R1 裁定);
    插入位置为 R2 复审更正:tool 须紧跟带 tool_calls 的 assistant,补尾会隔出下轮
    HumanMessage([... , AI(tc), Human, Tool])仍违反协议,就地插得 [..., AI(tc), Tool, Human]
    才双合规。多孤儿各自就地插(同条 AI 的多个申请单按 tool_calls 序紧邻补齐)。
    """
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    out: list[BaseMessage] = []
    for m in messages:
        out.append(m)
        if not isinstance(m, AIMessage):
            continue
        for tc in m.tool_calls or []:
            call_id = tc.get("id")
            if call_id and call_id not in answered:
                out.append(ToolMessage(content=_CANCELLED_RESULT, tool_call_id=call_id))
    return out

# suggest_actions 的固定出参:合法动作为空给提示,非空确认记录(工具本体零副作用)
_SUGGEST_EMPTY_HINT = ("未包含合法建议动作(可用:human=转人工客服、ticket=建工单跟进、"
                       "refund=申请退款表单),已忽略。")
_SUGGEST_RECORDED = "已记录建议动作,会在回复中告知用户。"


def _legal_actions(options: object) -> list[str]:
    """VALID_ACTIONS 子集过滤:非法动作(如 police)丢弃;保序,不去重(去重归调用侧)。"""
    if isinstance(options, str):   # 单测/弱模型可能给裸串,兜成单项
        options = [options]
    if not isinstance(options, list):
        return []
    return [o for o in options if o in VALID_ACTIONS]


@tool
async def suggest_actions(options: list[str]) -> str:
    """在回复里向用户给出建议动作(只记录、不执行,绝无副作用,绝不自行建单)。
    options 从合法动作中选:human=转人工客服,ticket=建工单跟进,refund=申请退款表单
    (售后判定这一单可退且用户提出退款/退货申请时,options 给 ["refund"])。
    用户明确要人工、或你处理不了其诉求时调用。"""
    legal = _legal_actions(options)
    return _SUGGEST_RECORDED if legal else _SUGGEST_EMPTY_HINT


def _evidence_block(evidence: list) -> str:
    """证据块渲染(knowledge/after_sales 两路共用):逐条渲染 question/answer/score,
    块头约定「序号即下列编号」。编号必须用 n(rerank 序)=前端角标键:evidence 列表是
    interleave_first_last 重排产物(位置 i 的 n ≠ i),按位置 enumerate 编号会让前端
    点 [2] 弹出另一条证据;非 dict 畸形条目先滤掉,不占号。"""
    items = [e for e in evidence if isinstance(e, dict)]   # 畸形条目先滤掉,不占号
    lines = [
        f"[{e.get('n', i)}] Q: {e.get('question', '')} A: {e.get('answer', '')} (score: {e.get('score', '')})"
        for i, e in enumerate(items, start=1)
    ]
    return ("\n\n## 本轮检索证据(引用哪条就在句末标注对应角标 [n],序号即下列编号)\n"
            + "\n".join(lines))


def _order_block(state: ChatGraphState) -> str:
    """售后路订单数据块(spec §5.4):订单六要素(订单号/状态/商品 qty×title/金额/
    下单时间/签收日期)+ 今天日期(7 天无理由窗口判定要用)。查单失败(order_lookup_ok
    =False)显式声明「未查到」,绝不留空壳块头让模型脑补;查单没跑过(纯政策问法等,
    order_data 为 None)→ 空串,不铺空块。"""
    lines: list[str] = []
    if state.get("order_lookup_ok") is False:
        lines.append("订单查询:未查到该订单")
    elif state.get("order_lookup_ok") and isinstance(state.get("order_data"), dict):
        order = state["order_data"]
        goods = "、".join(f"{item.get('qty', '')}×{item.get('title', '')}"
                          for item in (order.get("items") or []) if isinstance(item, dict))
        lines += [f"订单号:{order.get('order_id', '')}",
                  f"状态:{order.get('status', '')}",
                  f"商品:{goods}",
                  f"金额:{order.get('amount', '')}",
                  f"下单时间:{order.get('created_at', '')}",
                  f"签收日期:{order.get('signed_at') or '未签收'}"]
    if not lines:
        return ""
    return ("\n\n## 本轮订单数据(判定只以此为准,不得编造;今天日期:"
            + date.today().isoformat() + ")\n" + "\n".join(lines))


def _system_prompt(state: ChatGraphState) -> str:
    """按路由选 system prompt:knowledge 追加证据块;after_sales 换售后 prompt 并追加
    订单数据块 + 证据块(渲染与知识路同一套 [n] 角标逻辑);其余路原样,不带注入块。"""
    route = state.get("route")
    evidence = state.get("evidence") or []
    if route == "after_sales":
        prompt = AGENT_AFTER_SALES_SYSTEM_PROMPT + _order_block(state)
        return prompt + _evidence_block(evidence) if evidence else prompt
    if route != "knowledge":
        return AGENT_BUSINESS_SYSTEM_PROMPT
    return (AGENT_KNOWLEDGE_SYSTEM_PROMPT + _evidence_block(evidence) if evidence
            else AGENT_KNOWLEDGE_SYSTEM_PROMPT)


def _usage_tokens(acc: AIMessageChunk | None, in_messages: list[BaseMessage]) -> int:
    """本步 token 消耗:优先 provider 的 usage_metadata.total_tokens(chunk 相加时
    langchain 自动合并);无计量时 tiktoken cl100k 对输入各消息文本+输出正文近似。"""
    usage = acc.usage_metadata if acc is not None else None
    if usage and usage.get("total_tokens") is not None:
        return int(usage["total_tokens"])
    count = _default_counter()
    out_text = acc.text if acc is not None else ""
    in_text = sum(count(m.text if isinstance(m.text, str) else str(m.text)) for m in in_messages)
    return in_text + count(out_text)


def make_agent_node(llm: BaseChatModel, settings: Settings):
    """agent 节点(闭包注入 LLM 与 Settings);LangGraph 注入 config(RunnableConfig,
    configurable 里取 Toolkit/thread_id)与 writer(StreamWriter,发 SSE 事件帧)。"""

    async def agent(state: ChatGraphState, config: RunnableConfig, writer: StreamWriter) -> dict:
        configurable = config["configurable"]
        toolkit: Toolkit = configurable["toolkit"]
        thread_id = configurable.get("thread_id")

        # 双停止条件:用累加前的 state 值判定(即本步已耗),>= 而非 >
        over_limit = (state.get("agent_steps", 0) >= settings.agent_max_steps
                      or state.get("agent_tokens", 0) >= settings.agent_max_tokens)

        messages: list[BaseMessage] = [SystemMessage(content=_system_prompt(state))]
        messages += trim_history(list(state.get("messages") or []), settings.history_token_budget)

        # 孤儿消毒(R2 复审更正):合成回执**就地插到孤儿 AIMessage 之后**——下轮
        # HumanMessage 经 add_messages 已排在孤儿之后,补尾得 [..., AI(tc), Human, Tool]
        # 照样 400;重建新列表,零回写 state、不经 log_turn 落库
        messages = _sanitize_orphan_tool_calls(messages)

        # 工具面(协调裁定):售后路(spec §5.4)订单与政策证据均由子流程预取,业务工具
        # 一律不绑,只留 suggest_actions;超限强制收敛同款——spec §5「不能答则明说并
        # 建议转人工」在超限时仍须可达(模型调它 → tools 节点记建议发 actions 帧)。
        # 仍收敛:业务工具不可达,至多一次建议往返,烧钱环停得住。
        only_suggest = over_limit or state.get("route") == "after_sales"
        caller = (llm.bind_tools([suggest_actions]) if only_suggest
                  else llm.bind_tools(list(toolkit.business_tools) + [suggest_actions]))

        acc: AIMessageChunk | None = None
        async for chunk in caller.astream(messages, config):
            if chunk.text:   # tool_calls 的回答正文通常为空,delta 自然不吐(与旧编排一致)
                writer({"type": "delta", "content": chunk.text})
            acc = chunk if acc is None else acc + chunk

        tool_calls = list(acc.tool_calls or []) if acc is not None else []
        text = acc.text if acc is not None else ""
        usage = _usage_tokens(acc, messages)
        final_ai = AIMessage(content=text, tool_calls=tool_calls)

        logger.info("[node:agent] route=%s steps=%s/%s tokens+%s over_limit=%s tools=%s",
                    state.get("route"), state.get("agent_steps", 0), settings.agent_max_steps,
                    usage, over_limit, [tc.get("name") for tc in tool_calls])

        # 自评闸(仅最终收敛文本判定;sink best-effort,None 跳过)
        if not tool_calls and text.startswith(_REFUSAL_MARKER) and toolkit.low_conf_sink is not None:
            user_message = state.get("user_message") or ""
            await toolkit.low_conf_sink(user_message, "self_check", text[:200], thread_id,
                                        original_question=user_message)

        # agent_steps/agent_tokens 无 reducer,返回绝对值(累加前值 + 本步)
        return {
            "messages": [final_ai],
            "turn_messages": [final_ai],
            "agent_steps": state.get("agent_steps", 0) + 1,
            "agent_tokens": state.get("agent_tokens", 0) + usage,
        }

    return agent


def make_tools_node(settings: Settings):
    """tools 节点(闭包注入 Settings):逐个消化最后一条 AIMessage 的 tool_calls。
    suggest_actions 拦截合成 ToolMessage 不真执行;其余交 ToolRegistry(永不抛契约),
    给前端发 running/done 状态帧。"""

    async def tools(state: ChatGraphState, config: RunnableConfig, writer: StreamWriter) -> dict:
        toolkit: Toolkit = config["configurable"]["toolkit"]
        last = state["messages"][-1]
        registry = ToolRegistry(toolkit.business_tools, settings.tool_timeout_seconds,
                                settings.tool_max_retries, settings.tool_retry_delay_seconds)
        tmsgs: list[ToolMessage] = []
        actions: list[str] = []
        for tc in last.tool_calls or []:
            if tc.get("name") == SUGGEST_ACTIONS_NAME:
                args = tc.get("args")
                legal = _legal_actions(args.get("options") if isinstance(args, dict) else None)
                if not state.get("order_id"):
                    # 无单号不发 refund(spec §6.1 退款表单必须带单):否则前端挂出无法提交
                    # 的按钮、suggested_actions 也会留下空单号退款;human/ticket 不受影响
                    legal = [a for a in legal if a != "refund"]
                actions += [a for a in legal if a not in actions]
                event: dict = {"type": "actions", "options": legal, "reason": "agent"}
                if "refund" in legal:
                    # spec §6.1:options 含 refund 附当前子流程订单号(前端「申请退款」按钮要带单);
                    # human/ticket-only 事件保持原形状,不加该键
                    event["order_id"] = state.get("order_id")
                writer(event)
                tmsgs.append(ToolMessage(content=_SUGGEST_RECORDED if legal else _SUGGEST_EMPTY_HINT,
                                         tool_call_id=tc.get("id") or ""))
            else:
                writer({"type": "tool", "name": tc.get("name", ""), "status": "running"})
                tmsg, ok = await registry.execute(tc)
                writer({"type": "tool", "name": tc.get("name", ""), "status": "done", "ok": ok})
                tmsgs.append(tmsg)

        out: dict = {"messages": tmsgs, "turn_messages": tmsgs}
        if actions:
            # 与既有 suggested_actions 合并(键无 reducer,整键覆盖会丢早前轮次动作)
            prior = [a for a in (state.get("suggested_actions") or []) if a in VALID_ACTIONS]
            out["suggested_actions"] = prior + [a for a in actions if a not in prior]
        logger.info("[node:tools] tools=%s actions=%s",
                    [tc.get("name") for tc in last.tool_calls or []], out.get("suggested_actions"))
        return out

    return tools


def route_after_agent(state: ChatGraphState) -> str:
    """条件边路由:最后一条消息带 tool_calls → tools(执行回灌再战);否则 → log_turn
    (收敛,落库出图)。"""
    messages = state.get("messages") or []
    return "tools" if messages and getattr(messages[-1], "tool_calls", None) else "log_turn"
