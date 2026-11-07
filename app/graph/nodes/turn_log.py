# app/graph/nodes/turn_log.py
"""log_turn 落库节点:三条模板出口与 Agent 收敛路共同终点——本轮 turn_messages 写
MySQL(事实源),打一行汇总日志,返回空更新交边出图。文件名 turn_log 避让标准库
logging。

落库过滤(spec D1):messages 表只落两种行——user 原话、无 tool_calls 且正文非空的
assistant 终稿;ToolMessage 与带 tool_calls 的空正文 AIMessage 一律不落表。工具结果
只活在进程内 checkpoint(层 1 可见、层 2 压成一行标识、进梗概或消亡),表里只有对话
本身——数条数看不见工具帧涨,触发必须看用量。

best-effort 契约(同 low_confidence_sink 先例):落库失败只 warn 不抛——回复已对
用户完整流出,旁路写库挂了不能把整轮判死。消息落库分工(裁定,全章勿改):产消息
节点各自写 messages 与 turn_messages,本节点只持久化 + 打日志,不产任何消息。
"""
import logging

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from app.graph.state import ChatGraphState
from app.services.session_store import SessionStore

logger = logging.getLogger(__name__)


def _persistable(messages: list[BaseMessage]) -> list[BaseMessage]:
    """D1 落库过滤:留 HumanMessage 与「无 tool_calls 且正文非空」的 AIMessage,
    其余(ToolMessage、带 tool_calls 的空正文 AI、空/纯空白正文 AI)跳过。"""
    kept: list[BaseMessage] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            kept.append(m)
        elif isinstance(m, AIMessage) and not m.tool_calls and m.text.strip():
            kept.append(m)
    return kept


def make_log_turn(store: SessionStore):
    """log_turn 节点(闭包注入 store):过滤后持久化本轮消息(best-effort)+ 汇总日志。"""

    async def log_turn(state: ChatGraphState, config: RunnableConfig) -> dict:
        thread_id = config["configurable"].get("thread_id")
        turn = state.get("turn_messages", [])
        persisted = _persistable(turn)
        try:
            await store.append(thread_id, persisted)
        except Exception as exc:    # noqa: BLE001 — best-effort 契约,见模块 docstring
            logger.warning("[node:log_turn] 本轮消息落库失败(不影响主流程) thread_id=%s: %s",
                           thread_id, exc, exc_info=True)
        logger.info("[node:log_turn] route=%s intent=%s steps=%s tokens=%s actions=%s "
                    "persisted=%d/%d",
                    state.get("route"), state.get("intent"),
                    state.get("agent_steps", 0), state.get("agent_tokens", 0),
                    state.get("suggested_actions"),
                    len(persisted), len(turn))
        return {}

    return log_turn
