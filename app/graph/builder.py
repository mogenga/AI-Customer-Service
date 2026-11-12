# app/graph/builder.py
"""build_graph——ch06 图的整机组装:预处理/意图路由/知识路/业务 ReAct 环/售后确定性
子流程在此连成一张可执行图。本模块零业务逻辑,纯组装:节点注册名逐字、拓扑逐条连边,
对应 spec §3——

    START
      ▼
    assemble_ctx ──► resolve_ctx ──► classify_intent ──(route_by_intent)──┬─► retrieve_knowledge ──► confidence_gate
                                                          │                                        │(gate_route)
                                                          │                        过 ─► agent ◄────┘
                                                          │                        拦 ─► fallback_reply
                                                          ├─► complaint_reply                      ▲
                                                          ├─► chitchat_reply                       │
                                                          └─► after_sales_slot                    │
                                                                │(route_after_slot)                │
                                 scope=policy ─────────────────┼──► retrieve_knowledge             │
                                 scope=order,有单号 ───────────┼──► after_sales_fetch_order ──┐   │
                                 scope=order,无单号 ───────────┼──► after_sales_pick_order    │   │
                                                               │    (interrupt 订单卡片)      │   │
                                                               │      │ resume: order_id      │   │
                                                               │      ▼                       │   │
                                                               │      after_sales_fetch_order│   │
                                                               │      │(route_after_pick)     ▼   │
                                                               │      ├─► after_sales_retrieve ──┘
                                                               │      │    (订单相关:扩写+多路检索;
                                                               │      │     政策:query_faq 单路)
                                                               │      └─► after_sales_cancel_reply ──► log_turn
    agent ⇄ tools   ReAct 环:agent ─(有 tool_calls,route_after_agent)→ tools ─(只读批,route_after_tools)→ agent
                    写工具批:tools ─(route_after_tools,暂存待确认)→ ticket_confirm(interrupt 预览卡)→ agent
                                                                              agent ─(收敛)→ log_turn
    complaint_reply / chitchat_reply / fallback_reply / after_sales_cancel_reply ──────────────► log_turn ──► END

模型装配:指代消解/意图识别/主力 Agent/Query 扩写各自独立注入——intent_llm 缺省取
llm(生产侧意图用 temperature=0 的独立实例);resolve_llm None → resolve_ctx 原样透传
(单测/降级形态,消解是增益不是闸门);intent_small_llm 注入则小模型先判、低置信升级
大模型;expand_llm None → 售后检索不扩写、单查询原话。工具绑定面/停止条件等闭包依赖
由各 make_* 工厂注入;业务工具与多查询检索工具/订单卡片候选每轮经 Toolkit 注入。
ch07 起拓扑首站是 assemble_ctx(ctx_store/summarizer 缺省 None = InMemory 单测形态:
全空 snapshot 全量层 1、不触发摘要;生产装配归 Task 12)。
recursion_limit 不在此配——归服务层每调用 config 携带。
Settings 随编译产物走 config:`.with_config({"configurable": {"settings": settings}})`,
直挂节点(confidence_gate)经 config 取阈值——单测注入 Settings 即封闭,不读 .env;
每轮服务层 config 与其合并(configurable 键不冲突,实测 thread_id/toolkit/settings 并存)。
ch09 观测:`callbacks` 非 None 时再叠一次 `.with_config({"callbacks": callbacks})`——
Pregel.with_config 走 merge_configs,两次调用合并、不替换,settings 链与回调共存;
None(未配置/单测)完全不挂,图行为不变(spec D3)。
"""
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.core.config import Settings
from app.graph.nodes.after_sales import (
    after_sales_cancel_reply,
    after_sales_pick_order,
    after_sales_slot,
    make_after_sales_fetch_order,
    make_after_sales_retrieve_node,
    route_after_pick,
    route_after_slot,
)
from app.graph.nodes.agent import (
    TICKET_CONFIRM_NODE,
    make_agent_node,
    make_ticket_confirm_node,
    make_tools_node,
    route_after_agent,
    route_after_tools,
)
from app.graph.nodes.context import make_assemble_ctx
from app.graph.nodes.preprocess import (
    make_classify_intent,
    make_resolve_ctx,
    resolve_ctx,
    route_by_intent,
)
from app.graph.nodes.replies import chitchat_reply, complaint_reply, fallback_reply
from app.graph.nodes.retrieval import confidence_gate, gate_route, make_retrieve_knowledge
from app.graph.nodes.turn_log import make_log_turn
from app.graph.state import ChatGraphState
from app.services.session_store import SessionStore


def build_graph(*, llm: BaseChatModel, settings: Settings, store: SessionStore,
                checkpointer=None, intent_llm: BaseChatModel | None = None,
                resolve_llm: BaseChatModel | None = None,
                intent_small_llm: BaseChatModel | None = None,
                expand_llm: BaseChatModel | None = None,
                ctx_store=None, summarizer=None, audit=None,
                callbacks: list | None = None) -> CompiledStateGraph:
    """组装并编译整机图(checkpointer 缺省 InMemorySaver:单测/无持久化形态)。

    audit = 模型发起工具调用的审计回调(签名 = ToolAuditRepo.log 的关键字参数),透传给
    tools / ticket_confirm 两节点;None = 不审计(单测形态)。
    callbacks = 编译时挂一次的回调清单(ch09 Langfuse handler);None = 不挂(spec D3)。"""
    if intent_llm is None:
        intent_llm = llm
    if checkpointer is None:
        checkpointer = InMemorySaver()

    # 消解缺省透传(resolve_llm 未注入 = 单测/降级形态,增益不是闸门)
    resolve_node = (make_resolve_ctx(resolve_llm, timeout=settings.preprocess_timeout_seconds)
                    if resolve_llm is not None else resolve_ctx)
    classify_node = make_classify_intent(intent_llm, small_llm=intent_small_llm,
                                         escalation_threshold=settings.intent_escalation_threshold,
                                         timeout=settings.preprocess_timeout_seconds)

    builder = StateGraph(ChatGraphState)

    # 节点注册名逐字(名字即拓扑契约,路由函数返回值按名字寻址)
    builder.add_node("assemble_ctx", make_assemble_ctx(ctx_store, settings, summarizer))
    builder.add_node("resolve_ctx", resolve_node)
    builder.add_node("classify_intent", classify_node)
    builder.add_node("retrieve_knowledge", make_retrieve_knowledge(settings))
    builder.add_node("confidence_gate", confidence_gate)
    builder.add_node("agent", make_agent_node(llm, settings))
    builder.add_node("tools", make_tools_node(settings, audit=audit))
    builder.add_node(TICKET_CONFIRM_NODE, make_ticket_confirm_node(settings, audit=audit))
    builder.add_node("complaint_reply", complaint_reply)
    builder.add_node("chitchat_reply", chitchat_reply)
    builder.add_node("fallback_reply", fallback_reply)
    builder.add_node("after_sales_slot", after_sales_slot)
    builder.add_node("after_sales_fetch_order", make_after_sales_fetch_order(settings))
    builder.add_node("after_sales_pick_order", after_sales_pick_order)
    builder.add_node("after_sales_retrieve", make_after_sales_retrieve_node(settings, expand_llm))
    builder.add_node("after_sales_cancel_reply", after_sales_cancel_reply)
    builder.add_node("log_turn", make_log_turn(store))

    # 边逐条连(五条条件边 + 固定边,五出口终汇 log_turn)
    builder.add_edge(START, "assemble_ctx")
    builder.add_edge("assemble_ctx", "resolve_ctx")
    builder.add_edge("resolve_ctx", "classify_intent")
    builder.add_conditional_edges("classify_intent", route_by_intent)
    builder.add_conditional_edges("after_sales_slot", route_after_slot)
    builder.add_conditional_edges("after_sales_pick_order", route_after_pick)
    builder.add_edge("after_sales_fetch_order", "after_sales_retrieve")
    builder.add_edge("after_sales_retrieve", "confidence_gate")
    builder.add_edge("retrieve_knowledge", "confidence_gate")
    builder.add_conditional_edges("confidence_gate", gate_route)
    builder.add_conditional_edges("agent", route_after_agent)
    # ch08 D7:写工具暂存 → ticket_confirm 预览卡;只读批 → 回 agent
    builder.add_conditional_edges("tools", route_after_tools)
    builder.add_edge(TICKET_CONFIRM_NODE, "agent")
    builder.add_edge("complaint_reply", "log_turn")
    builder.add_edge("chitchat_reply", "log_turn")
    builder.add_edge("fallback_reply", "log_turn")
    builder.add_edge("after_sales_cancel_reply", "log_turn")
    builder.add_edge("log_turn", END)

    compiled = builder.compile(checkpointer=checkpointer).with_config(
        {"configurable": {"settings": settings}})
    if callbacks is not None:
        # ch09:第二次 with_config 走 merge_configs,与 settings 链合并而非替换(spec D3)
        compiled = compiled.with_config({"callbacks": callbacks})
    return compiled
