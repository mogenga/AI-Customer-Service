# app/graph/builder.py
"""build_graph——ch05 图的整机组装:Task 3–6 的节点与路由函数在此连成一张可执行图。

本模块零业务逻辑,纯组装:节点注册名逐字、拓扑逐条连边,对应 spec §3——

    START
      ▼
    resolve_ctx ──► classify_intent ──(route_by_intent)──┬─► retrieve_knowledge ──► confidence_gate
                                                          │                                        │(gate_route)
                                                          │                        过 ─► agent ◄────┘
                                                          │                        拦 ─► fallback_reply
                                                          ├─► complaint_reply                      ▲
                                                          └─► chitchat_reply                      │
                                                                                                  │
    agent ⇄ tools   ReAct 环:agent ─(有 tool_calls,route_after_agent)→ tools ─(回灌)→ agent ─(收敛)─┘
    complaint_reply / chitchat_reply / fallback_reply ──────────────────────────────────────────► log_turn ──► END

模型装配:意图识别与主力 Agent 可各自独立给模型(intent_llm 缺省取 llm;生产侧意图
用 temperature=0 的独立实例),工具绑定面/停止条件等闭包依赖由各 make_* 工厂注入。
recursion_limit 不在此配——归服务层(Task 8)每调用 config 携带。
"""
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.core.config import Settings
from app.graph.nodes.agent import make_agent_node, make_tools_node, route_after_agent
from app.graph.nodes.preprocess import make_classify_intent, resolve_ctx, route_by_intent
from app.graph.nodes.replies import chitchat_reply, complaint_reply, fallback_reply
from app.graph.nodes.retrieval import confidence_gate, gate_route, make_retrieve_knowledge
from app.graph.nodes.turn_log import make_log_turn
from app.graph.state import ChatGraphState
from app.services.session_store import SessionStore


def build_graph(*, llm: BaseChatModel, settings: Settings, store: SessionStore,
                checkpointer=None, intent_llm: BaseChatModel | None = None) -> CompiledStateGraph:
    """组装并编译整机图(checkpointer 缺省 InMemorySaver:单测/无持久化形态)。"""
    if intent_llm is None:
        intent_llm = llm
    if checkpointer is None:
        checkpointer = InMemorySaver()

    builder = StateGraph(ChatGraphState)

    # 节点注册名逐字(名字即拓扑契约,路由函数返回值按名字寻址)
    builder.add_node("resolve_ctx", resolve_ctx)
    builder.add_node("classify_intent", make_classify_intent(intent_llm))
    builder.add_node("retrieve_knowledge", make_retrieve_knowledge(settings))
    builder.add_node("confidence_gate", confidence_gate)
    builder.add_node("agent", make_agent_node(llm, settings))
    builder.add_node("tools", make_tools_node(settings))
    builder.add_node("complaint_reply", complaint_reply)
    builder.add_node("chitchat_reply", chitchat_reply)
    builder.add_node("fallback_reply", fallback_reply)
    builder.add_node("log_turn", make_log_turn(store))

    # 边逐条连(三条条件边 + 固定边,四出口终汇 log_turn)
    builder.add_edge(START, "resolve_ctx")
    builder.add_edge("resolve_ctx", "classify_intent")
    builder.add_conditional_edges("classify_intent", route_by_intent)
    builder.add_edge("retrieve_knowledge", "confidence_gate")
    builder.add_conditional_edges("confidence_gate", gate_route)
    builder.add_conditional_edges("agent", route_after_agent)
    builder.add_edge("tools", "agent")
    builder.add_edge("complaint_reply", "log_turn")
    builder.add_edge("chitchat_reply", "log_turn")
    builder.add_edge("fallback_reply", "log_turn")
    builder.add_edge("log_turn", END)

    return builder.compile(checkpointer=checkpointer)
