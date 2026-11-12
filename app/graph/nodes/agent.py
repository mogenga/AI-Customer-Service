# app/graph/nodes/agent.py
"""ReAct 主力 Agent 的两节点:agent(图内手绘 ReAct 环的「想」半步)与 tools(「做」半步),
外加写工具确认节点 ticket_confirm(ch08)、条件边路由 route_after_agent/route_after_tools
与控制工具 suggest_actions。

环的走法(组装任务连线):agent →(有 tool_calls)→ tools →(回灌)→ agent → … →
(无 tool_calls)→ log_turn。停不下来就烧钱,双停止条件兜底:步数 agent_max_steps /
token agent_max_tokens,判定用累加前的 state 值(即本步已耗);任一触顶只绑
suggest_actions 单工具强制收敛——业务工具全屏蔽,spec §5 的转人工建议仍可达。

工具面(协调裁定;ch08 D16 修订):所有路(含售后)绑 business_tools + suggest_actions,
不含 query_faq——知识路证据由检索节点预取(证据预取架构),agent 不补检索;售后路的
订单与政策证据虽由子流程预取,只读工具(内置 + MCP)仍可达。超限强制收敛只留
suggest_actions。
suggest_actions 是控制工具:本体零副作用只回执文本,tools 节点拦截合成 ToolMessage 不真
执行,动作全集 VALID_ACTIONS=(human/ticket/refund) 过滤;无 order_id 时 refund 从
legal 中剔除(退款表单必须带单,不发不可提交的按钮);actions 事件 options 含 refund
时附 order_id(当前子流程订单号,spec §6.1),human/ticket-only 事件形状不变。

自评闸沿 ch04 契约:最终收敛文本(无 tool_calls)以「【无法回答】」开头 → low_conf_sink
落池(best-effort,None 跳过),拒答文本此时已对用户完整流出。token 计量:优先 provider
的 usage_metadata.total_tokens,无计量场景(fake 单测/未回计量)用 cl100k 近似——
口径全链路唯一,一律走 app/core/tokens.count_tokens(D9;ch02 裁剪模块的旧计数器
已收敛到此,裁剪模块随本章退役)。

喂模型拼装(D6,agent 每一步含 ReAct 步 2+ 同形,装配顺序逐字):

    [System(按路由取人设,纯净无变量块)]
    [trim_messages(model_history)]        ← 层 2 半压 + 层 1 原文 + 本轮 Human(尾)
    [Human(背景块:早期梗概投影 + 检索证据 + 订单数据 + 今天日期,按需出现)]
    [本轮在途 ReAct:AI(tool_calls)→Tool→…](turn_messages[1:],剔首条本轮 Human)

本轮用户原话不再单独重建——它是 model_history 的尾条(assemble_ctx 组装契约),杜绝
「同一句话以两个对象入列」。证据块/订单数据块/日期从 system 挪进背景块(D6):system
每轮字面稳定,上游前缀缓存不废;三路注入内容全空就不加块(业务路裸 system 与现状同形)。
背景块 Human role,OpenAI 兼容上游接受连续 Human。

滑窗兜底(D8):锚点按整轮切层正常永远装得下,langchain trim_messages 只是组装最后一道
保险(异常巨轮兜底)。strategy="last" 保最新;start_on="human" 保证保留窗从 Human 起步
——层 2/层 1 按 D2 对齐合并后工具组内部有序,从 Human 边界裁切永不裁出孤儿 ToolMessage
(裁切点若落在组内,起步非 Human 的组被整组前剔);**不用 end_on**——那会把最新 assistant
终稿裁掉。max_tokens 取 compute_history_budget().history(安全网口径:各带由锚点保证
装得下,这里只防异常);System 外置不参与 trim,token_counter 与 D9 唯一口径同源。

孤儿消毒(R1 评审裁定,移植 ch02 ChatService 同款):断连/异常落在 agent→tools
窗口时,checkpointer 残留「AI(tool_calls) 无回执」半轮,原样回灌给上游会 400 且该会话
每轮复现。每次 LLM 调用前对喂给模型的 messages 副本消毒:合成回执 ToolMessage **就地
插到孤儿 AIMessage 之后**(R2 复审更正:tool 须紧跟带 tool_calls 的 assistant——下轮
HumanMessage 经 add_messages 已排在孤儿之后,补尾得 [..., AI(tc), Human, Tool] 照样
400);只动副本(重建新列表)、不回写、不经 log_turn 落库(D18:消毒对象 = 组装产物
model_history + 在途段拼出的副本,语义不变)。

tools 节点(D11):真工具结果在合成 ToolMessage **入 state 之前**按
tool_result_max_tokens 截断(尾部替换「…[截断]」)——D7 预算公式的 ReAct 峰值项
(×agent_max_steps)才真正封顶,checkpoint 里也不留巨型结果;suggest_actions 拦截回执
是合成短文本,不经截断。

ch08 写工具确认流(D7):tools 节点遇 kind="write" 的 spec 先按引擎同一口径校验参数
(validate_args);不合法 → 调 registry.execute 拿 invalid_args 回执(引擎先校验、不会
执行,并落「校验拦下」审计);合法 → 暂存 pending_write_tool_call、给其后本轮未执行的
调用各合成 cancelled 回执(协议合规:带 tool_calls 的 AIMessage 必须有对应 ToolMessage)
并 break。route_after_tools 据此去 ticket_confirm(interrupt 预览卡,无 writer——resume
重跑纪律同 ch06 订单卡片)或回 agent。ticket_confirm 的审计单一来源 = 引擎:确认路径
execute(confirmed=True) 落终态;取消路径 execute(confirmed=False) 触发引擎「权限拒绝」
审计,节点只覆写回执文案。模型发起的调用一律带 conversation_id(thread_id)与 toolkit
的 specs/timeouts 覆盖表(MCP 工具用 mcp_call_timeout_seconds)。
"""
import json
import logging
from datetime import date

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import trim_messages
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.types import StreamWriter, interrupt

from app.core.config import Settings
from app.core.tokens import count_tokens
from app.graph.prompts import (
    AGENT_AFTER_SALES_SYSTEM_PROMPT,
    AGENT_BUSINESS_SYSTEM_PROMPT,
    AGENT_KNOWLEDGE_SYSTEM_PROMPT,
    VALID_ACTIONS,
)
from app.graph.state import ChatGraphState, Toolkit
from app.services.context_budget import compute_history_budget
from app.services.evidence_confidence import snapshot_evidence
from app.tools.catalog import ToolSpec
from app.tools.registry import ToolAuditHook, ToolRegistry, validate_args

logger = logging.getLogger(__name__)

SUGGEST_ACTIONS_NAME = "suggest_actions"

# 工单确认节点的图内节点名(route_after_tools 返回值 / builder 注册名逐字)
TICKET_CONFIRM_NODE = "ticket_confirm"

# ticket_confirm interrupt value 的 type 键值(服务层按它分派成 ticket_preview 帧;
# 导出常量防两处字符串漂移)
TICKET_PREVIEW_TYPE = "ticket_preview"

# 写工具暂存后,其后未执行调用的合成回执(D7:协议合规,未发生调用不落审计)
_WRITE_DEFERRED_RESULT = json.dumps({"error": "cancelled", "detail": "已转建单确认,本次未执行"},
                                    ensure_ascii=False)

# 用户在预览卡上取消建单的回执文案(ticket_confirm 覆写引擎的 permission_denied 正文)
_TICKET_CANCELLED_REPLY = "用户取消了本次建单,未创建工单"

# interrupt 的模块级间接引用:测试 monkeypatch 本模块符号(先例:after_sales)
_interrupt = interrupt

# 自评闸拒答标记(System Prompt 逐字约定;沿 ch04 自评闸契约)
_REFUSAL_MARKER = "【无法回答】"

# 孤儿消毒的合成回执正文(断连时合成 cancelled 回执,ch02 ChatService 语义移植)
_CANCELLED_RESULT = json.dumps({"error": "cancelled"}, ensure_ascii=False)

# 工具结果截断(D11)的尾部标记
_TRUNCATION_SUFFIX = "…[截断]"

# model_ctx 逐条行(D10)的角色名与截断宽度
_ROLE_NAMES: dict[type, str] = {SystemMessage: "系统", HumanMessage: "用户",
                                AIMessage: "客服", ToolMessage: "工具"}
_TOOL_LINE_CHARS = 80


def _list_tokens(messages: list[BaseMessage]) -> int:
    """消息列表 token 估算(D9 唯一口径):trim_messages 的 token_counter 与 model_ctx
    的 window_tokens/total_est 共用本函数——预算与留痕同源,log == 实发口径。"""
    return sum(count_tokens(m.text if isinstance(m.text, str) else str(m.text))
               for m in messages)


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


def _normalize_call_id(raw: object) -> str:
    """tool_call id 归一(同 Task 5 引擎口径):str 原样、int/float 强转,其余(None/dict/
    list 等非标量)兜空串——ToolMessage 的 pydantic 只认 str/UUID/int/float,非标量会抛穿
    「永不抛出」契约。合成回执全部经此归一。"""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, (int, float)):
        return str(raw)
    return ""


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
    """按路由选纯人设 system prompt(ch07 D6):证据块/订单数据块已从 system 摘除
    (挪去背景块 Human,见 _context_block),三路逐字等于 prompts 常量——system 每轮
    字面稳定,上游前缀缓存不废。"""
    route = state.get("route")
    if route == "after_sales":
        return AGENT_AFTER_SALES_SYSTEM_PROMPT
    if route != "knowledge":
        return AGENT_BUSINESS_SYSTEM_PROMPT
    return AGENT_KNOWLEDGE_SYSTEM_PROMPT


def _context_block(state: ChatGraphState) -> str:
    """背景块(D6,Human role):早期梗概投影 + 检索证据块 + 订单数据块(含今天日期)
    按需拼装——三部分各自空缺就跳过(证据空不铺块头、查单没跑不铺订单块),整体为空
    返回空串(调用侧据此不加块:业务路裸 system 与现状同形,无块轮连第二条 Human 都没有)。"""
    parts: list[str] = []
    summary = state.get("ctx_summary") or ""
    if summary:
        parts.append("## 早期对话梗概(背景,供参考)\n" + summary)
    evidence = state.get("evidence") or []
    if evidence:
        parts.append(_evidence_block(evidence))
    order = _order_block(state)
    if order:
        parts.append(order)
    return "\n\n".join(parts)


def _truncate_tool_result(tmsg: ToolMessage, limit: int) -> ToolMessage:
    """D11:工具结果按 tool_result_max_tokens 截断(仅真工具结果走这里;suggest_actions
    拦截回执是合成短文本,不经本函数)。按字符等比折算保留量:estimate = 字符总数 ×
    limit / token 估算(防除零、估出 <1 兜 1),尾部替换「…[截断]」——截断在入 state
    前发生,ReAct 峰值(D7 公式 ×agent_max_steps 项)才真正被封顶,checkpoint 同样
    不留巨型结果。"""
    text = tmsg.text if isinstance(tmsg.text, str) else str(tmsg.text)
    tokens = count_tokens(text)
    if tokens <= limit:
        return tmsg
    estimate = int(len(text) * limit / tokens) if tokens > 0 else 1
    if estimate < 1:
        estimate = 1
    return ToolMessage(content=text[:estimate] + _TRUNCATION_SUFFIX,
                       tool_call_id=tmsg.tool_call_id)


def _model_ctx_line(m: BaseMessage) -> str:
    """model_ctx 逐条行(D10)的消息侧渲染:带 tool_calls 的 AI 渲染申请单计数
    (客服: (工具调用 2 项));工具回执只留前 80 字;其余全文。"""
    if isinstance(m, AIMessage) and m.tool_calls:
        return f"(工具调用 {len(m.tool_calls)} 项)"
    text = m.text if isinstance(m.text, str) else str(m.text)
    return text[:_TOOL_LINE_CHARS] if isinstance(m, ToolMessage) else text


def _usage_tokens(acc: AIMessageChunk | None, in_messages: list[BaseMessage]) -> int:
    """本步 token 消耗:优先 provider 的 usage_metadata.total_tokens(chunk 相加时
    langchain 自动合并);无计量时 cl100k 对输入各消息文本+输出正文近似(D9 同款口径)。"""
    usage = acc.usage_metadata if acc is not None else None
    if usage and usage.get("total_tokens") is not None:
        return int(usage["total_tokens"])
    out_text = acc.text if acc is not None else ""
    return _list_tokens(in_messages) + count_tokens(out_text)


def make_agent_node(llm: BaseChatModel, settings: Settings):
    """agent 节点(闭包注入 LLM 与 Settings);LangGraph 注入 config(RunnableConfig,
    configurable 里取 Toolkit/thread_id)与 writer(StreamWriter,发 SSE 事件帧)。
    滑窗预算(D8 安全网口径)在闭包里算一次,节点热路径零重复计算(context 节点同款)。"""
    history_budget = compute_history_budget(settings).history

    async def agent(state: ChatGraphState, config: RunnableConfig, writer: StreamWriter) -> dict:
        configurable = config["configurable"]
        toolkit: Toolkit = configurable["toolkit"]
        thread_id = configurable.get("thread_id")

        # 双停止条件:用累加前的 state 值判定(即本步已耗),>= 而非 >
        over_limit = (state.get("agent_steps", 0) >= settings.agent_max_steps
                      or state.get("agent_tokens", 0) >= settings.agent_max_tokens)

        # D6 拼装(每一步含 ReAct 步 2+ 同形):
        #   [System(纯人设)] + [trim_messages(model_history)] + [Human(背景块,按需)]
        #   + [本轮在途 ReAct = turn_messages[1:](剔首条 resolve_ctx 的本轮 Human)]
        # 本轮用户原话是 model_history 的尾条(assemble_ctx 组装契约),不单独重建;
        # trim 兜底见模块 docstring D8 注(strategy=last/start_on=human、不用 end_on)。
        history = trim_messages(
            list(state.get("model_history") or []),
            max_tokens=history_budget,
            strategy="last",
            start_on="human",
            token_counter=_list_tokens,
        )
        # 防御性兜底(C2):本轮问题若不在组装历史尾部(空历史/上游退化/历史错位),
        # 在这里补一条 Human——问题绝不丢;尾条恰为本轮原话(正常契约)则零动作,
        # 不让同一句话以两个对象入列。
        user_message = state.get("user_message") or ""
        if user_message and not (history and isinstance(history[-1], HumanMessage)
                                 and history[-1].text == user_message):
            history = [*history, HumanMessage(content=user_message)]
        block = _context_block(state)
        messages: list[BaseMessage] = [SystemMessage(content=_system_prompt(state))]
        messages += history
        if block:
            messages.append(HumanMessage(content=block))
        messages += list(state.get("turn_messages") or [])[1:]

        # 孤儿消毒(R2 复审更正):合成回执**就地插到孤儿 AIMessage 之后**——下轮
        # HumanMessage 经 add_messages 已排在孤儿之后,补尾得 [..., AI(tc), Human, Tool]
        # 照样 400;重建新列表,零回写 state、不经 log_turn 落库
        messages = _sanitize_orphan_tool_calls(messages)

        # 工具面(ch08 D16 修订):所有路(含售后)绑全清单 + suggest_actions——售后路的
        # 证据虽已预取,只读工具(含 MCP)仍可达;仅超限强制收敛时只留 suggest_actions——
        # spec §5「不能答则明说并建议转人工」在超限时仍须可达(模型调它 → tools 节点记
        # 建议发 actions 帧)。仍收敛:业务工具不可达,至多一次建议往返,烧钱环停得住。
        caller = (llm.bind_tools([suggest_actions]) if over_limit
                  else llm.bind_tools(list(toolkit.business_tools) + [suggest_actions]))

        # model_ctx 留痕(D10,调模型前打实际发出的):一行头(会话/路由/梗概字数/滑窗
        # 条数与 token/整体估算)+ 梗概全文行 + 实际消息列表逐条 #k 行(log == prompt)
        summary = state.get("ctx_summary") or ""
        logger.info(
            "%s",
            "\n".join(
                [f"[ctx:model_ctx] thread={thread_id} route={state.get('route')} "
                 f"summary_chars={len(summary)} window_msgs={len(history)} "
                 f"window_tokens={_list_tokens(history)} total_est={_list_tokens(messages)}",
                 f"summary={summary or '-'}",
                 *[f"#{k} {_ROLE_NAMES.get(type(m), type(m).__name__)}: {_model_ctx_line(m)}"
                   for k, m in enumerate(messages)]]))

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

        # 自评闸(仅最终收敛文本判定;sink best-effort,None 跳过)。
        # ch09:带上本轮的证据快照(Top5)——有证据却拒答与真没证据,审核页据此分流
        if not tool_calls and text.startswith(_REFUSAL_MARKER) and toolkit.low_conf_sink is not None:
            user_message = state.get("user_message") or ""
            await toolkit.low_conf_sink(user_message, "self_check", text[:200], thread_id,
                                        original_question=user_message,
                                        retrieved_chunks=snapshot_evidence(
                                            state.get("evidence") or []))

        # agent_steps/agent_tokens 无 reducer,返回绝对值(累加前值 + 本步)
        return {
            "messages": [final_ai],
            "turn_messages": [final_ai],
            "agent_steps": state.get("agent_steps", 0) + 1,
            "agent_tokens": state.get("agent_tokens", 0) + usage,
        }

    return agent


def _registry_for(toolkit: Toolkit, settings: Settings, audit: ToolAuditHook | None) -> ToolRegistry:
    """模型发起调用的统一执行引擎:specs/tool_specs 判读写与校验;超时按名字覆盖——
    MCP 工具用 mcp_call_timeout_seconds,内置回落 tool_timeout_seconds。审计走注入的回调
    (None = 不审计,单测形态)。query_faq 类长工具不在模型工具面,此处不加覆盖。"""
    timeouts = {name: settings.mcp_call_timeout_seconds
                for name, spec in (toolkit.tool_specs or {}).items() if spec.source == "mcp"}
    return ToolRegistry(list(toolkit.business_tools), settings.tool_timeout_seconds,
                        settings.tool_max_retries, settings.tool_retry_delay_seconds,
                        timeouts=timeouts, specs=toolkit.tool_specs, audit=audit)


def make_tools_node(settings: Settings, audit: ToolAuditHook | None = None):
    """tools 节点(闭包注入 Settings 与可选审计回调):逐个消化最后一条 AIMessage 的
    tool_calls。suggest_actions 拦截合成 ToolMessage 不真执行;写工具(ch08 D7)先校验,
    不合法回 invalid_args(引擎路径),合法则暂存 pending 并给后续调用合成 cancelled 回执;
    其余交 ToolRegistry(永不抛契约),给前端发 running/done 状态帧;真工具结果入 state
    前按 tool_result_max_tokens 截断(D11)。"""

    async def tools(state: ChatGraphState, config: RunnableConfig, writer: StreamWriter) -> dict:
        configurable = config["configurable"]
        toolkit: Toolkit = configurable["toolkit"]
        thread_id = configurable.get("thread_id")
        last = state["messages"][-1]
        registry = _registry_for(toolkit, settings, audit)
        specs = toolkit.tool_specs or {}
        calls = list(last.tool_calls or [])
        tmsgs: list[ToolMessage] = []
        actions: list[str] = []
        pending: dict | None = None
        for index, tc in enumerate(calls):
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
                                         tool_call_id=_normalize_call_id(tc.get("id"))))
                continue

            name = tc.get("name")
            spec: ToolSpec | None = specs.get(name) if isinstance(name, str) else None
            if spec is not None and spec.kind == "write":
                args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                if validate_args(spec, args):
                    # 不合法:走引擎拿 invalid_args 回执(引擎先校验、不执行,并落「校验拦下」
                    # 审计)——与只读调用的错误 envelope 同一口径,不弹卡片、不发状态帧
                    # (工具零调用,前端不该看到「调用了」)
                    tmsg, _ok = await registry.execute(tc, conversation_id=thread_id,
                                                       trace_config=config)
                    tmsgs.append(tmsg)
                    continue
                # 合法:暂存待确认(不发状态帧、不出回执——回执归确认节点),其后本轮未执行
                # 的调用各合成 cancelled 回执(协议合规;未发生调用不落审计),本批到此为止
                pending = {"name": tc.get("name"), "args": args, "id": tc.get("id")}
                tmsgs += [ToolMessage(content=_WRITE_DEFERRED_RESULT,
                                      tool_call_id=_normalize_call_id(tail.get("id")))
                          for tail in calls[index + 1:]]
                break

            writer({"type": "tool", "name": tc.get("name", ""), "status": "running"})
            tmsg, ok = await registry.execute(tc, conversation_id=thread_id,
                                              trace_config=config)
            writer({"type": "tool", "name": tc.get("name", ""), "status": "done", "ok": ok})
            # D11:截断在入 state 前发生(ReAct 峰值真封顶;拦截回执是合成短文本,不经此)
            tmsgs.append(_truncate_tool_result(tmsg, settings.tool_result_max_tokens))

        out: dict = {"messages": tmsgs, "turn_messages": tmsgs,
                     "pending_write_tool_call": pending}
        if actions:
            # 与既有 suggested_actions 合并(键无 reducer,整键覆盖会丢早前轮次动作)
            prior = [a for a in (state.get("suggested_actions") or []) if a in VALID_ACTIONS]
            out["suggested_actions"] = prior + [a for a in actions if a not in prior]
        logger.info("[node:tools] tools=%s actions=%s pending=%s",
                    [tc.get("name") for tc in last.tool_calls or []],
                    out.get("suggested_actions"),
                    pending.get("name") if pending else None)
        return out

    return tools


def make_ticket_confirm_node(settings: Settings, audit: ToolAuditHook | None = None):
    """工单确认节点(D7):interrupt 预览卡等用户确认,resume 后经引擎执行或取消。

    硬约束(同 ch06 订单卡片,spec §3 探针):interrupt 前零 writer、零消息——resume 时
    节点从头重跑,提前发出的事件会重放;预览卡由服务层从 __interrupt__ 翻译成 SSE。故本
    节点只接 state/config(无 writer)。

    resume 归一:仅 {"confirmed": True}(恰好 True)放行 → execute(tc, confirmed=True) 执行
    写工具,ToolMessage 回灌;其余(False/垃圾值/None)按取消:execute(confirmed=False)
    触发引擎「权限拒绝」审计并拿回执,再覆写为取消话术(同一 tool_call_id)——单一审计
    路径,节点不手写审计。两条路径都清空 pending_write_tool_call。
    """

    async def ticket_confirm(state: ChatGraphState, config: RunnableConfig) -> dict:
        pending = state.get("pending_write_tool_call")
        if not pending:
            logger.warning("[node:ticket_confirm] 无待确认写调用,直接放行")
            return {"pending_write_tool_call": None}

        configurable = config["configurable"]
        toolkit: Toolkit = configurable["toolkit"]
        thread_id = configurable.get("thread_id")
        args = pending.get("args") if isinstance(pending.get("args"), dict) else {}
        resume = _interrupt({"type": TICKET_PREVIEW_TYPE,
                             "ticket_type": args.get("ticket_type"),
                             "description": args.get("description")})
        confirmed = isinstance(resume, dict) and resume.get("confirmed") is True
        logger.info("[node:ticket_confirm] tool=%s confirmed=%s",
                    pending.get("name"), confirmed)

        registry = _registry_for(toolkit, settings, audit)
        tool_call = {"name": pending.get("name"), "args": args, "id": pending.get("id")}
        tmsg, ok = await registry.execute(tool_call, conversation_id=thread_id,
                                          confirmed=confirmed, trace_config=config)
        if not confirmed:
            # 引擎已落「权限拒绝」审计;回执换成用户可见的取消话术(同一调用 id)。
            # 合成短文本,不经截断(D11 只管真工具结果)
            tmsg = ToolMessage(content=_TICKET_CANCELLED_REPLY, tool_call_id=tmsg.tool_call_id)
        else:
            # D11 同口径:真写工具结果同样是「真工具结果」,入 state 前截断
            tmsg = _truncate_tool_result(tmsg, settings.tool_result_max_tokens)
        logger.info("[node:ticket_confirm] tool=%s executed=%s", pending.get("name"), ok)
        return {"messages": [tmsg], "turn_messages": [tmsg], "pending_write_tool_call": None}

    return ticket_confirm


def route_after_agent(state: ChatGraphState) -> str:
    """条件边路由:最后一条消息带 tool_calls → tools(执行回灌再战);否则 → log_turn
    (收敛,落库出图)。"""
    messages = state.get("messages") or []
    return "tools" if messages and getattr(messages[-1], "tool_calls", None) else "log_turn"


def route_after_tools(state: ChatGraphState) -> str:
    """条件边路由(ch08 D7):本批暂存了待确认写调用 → ticket_confirm(预览卡);
    否则回 agent 继续 ReAct。"""
    return TICKET_CONFIRM_NODE if state.get("pending_write_tool_call") else "agent"
