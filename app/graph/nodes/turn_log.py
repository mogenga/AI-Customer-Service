# app/graph/nodes/turn_log.py
"""log_turn 落库节点:三条模板出口与 Agent 收敛路共同终点——本轮 turn_messages 写
MySQL(事实源),打一行汇总日志,返回空更新交边出图。文件名 turn_log 避让标准库
logging。

best-effort 契约(同 low_confidence_sink 先例):落库失败只 warn 不抛——回复已对
用户完整流出,旁路写库挂了不能把整轮判死。消息落库分工(裁定,全章勿改):产消息
节点各自写 messages 与 turn_messages,本节点只持久化 + 打日志,不产任何消息。
"""
import logging

from langchain_core.runnables import RunnableConfig

from app.graph.state import ChatGraphState
from app.services.session_store import SessionStore

logger = logging.getLogger(__name__)


def make_log_turn(store: SessionStore):
    """log_turn 节点(闭包注入 store):持久化本轮消息(best-effort)+ 汇总日志。"""

    async def log_turn(state: ChatGraphState, config: RunnableConfig) -> dict:
        thread_id = config["configurable"].get("thread_id")
        try:
            await store.append(thread_id, state.get("turn_messages", []))
        except Exception as exc:    # noqa: BLE001 — best-effort 契约,见模块 docstring
            logger.warning("[node:log_turn] 本轮消息落库失败(不影响主流程) thread_id=%s: %s",
                           thread_id, exc, exc_info=True)
        logger.info("[node:log_turn] route=%s intent=%s steps=%s tokens=%s actions=%s",
                    state.get("route"), state.get("intent"),
                    state.get("agent_steps", 0), state.get("agent_tokens", 0),
                    state.get("suggested_actions"))
        return {}

    return log_turn
