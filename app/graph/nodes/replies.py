# app/graph/nodes/replies.py
"""固定回复三出口:闲聊 chitchat_reply、投诉 complaint_reply、兜底 fallback_reply。

三条不进 LLM 的模板路:话术逐字取自 app/graph/prompts.py 常量,节点只做两件事——
经 writer: StreamWriter 把事件帧流出(reply 正文帧,投诉再补 actions 帧、兜底再补
low_conf 信号帧),把 AIMessage 写进状态。fallback 只发信号不落池:零召回/低分的
入池在 ch04 检索闸(query_faq 工具内)已完成,这里 conversation_id 取 config 注入
的 thread_id;low_conf 帧**仅当 state.evidence_pooled 为真**(即证据空确因闸拦落池)
才发——空关键词/超时等未落池的空证据源不帧,信号帧与真实落池一一对应。

消息落库分工(裁定,全章勿改):每个产消息节点自己同时写 messages 与 turn_messages
两键;log_turn(turn_log.py)只持久化 + 打日志,不再产出消息。
投诉出口的 actions 帧与 suggested_actions 固定为 human+ticket(VALID_ACTIONS 当前全集
还含售后路的 refund):安抚话术只给出口、不替用户选,用户点的动作由路由层接走。
"""
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import StreamWriter

from app.graph.prompts import CHITCHAT_REPLY, COMPLAINT_REPLY, FALLBACK_REPLY
from app.graph.state import ChatGraphState


async def chitchat_reply(state: ChatGraphState, writer: StreamWriter) -> dict:
    """闲聊出口:轻松话术一帧流完,不进 LLM。"""
    writer({"type": "reply", "text": CHITCHAT_REPLY, "kind": "chitchat"})
    return {
        "reply_text": CHITCHAT_REPLY,
        "messages": [AIMessage(content=CHITCHAT_REPLY)],
        "turn_messages": [AIMessage(content=CHITCHAT_REPLY)],
    }


async def complaint_reply(state: ChatGraphState, writer: StreamWriter) -> dict:
    """投诉出口:先流安抚话术,再给转人工/建工单的 actions 帧,回写 suggested_actions。"""
    writer({"type": "reply", "text": COMPLAINT_REPLY, "kind": "complaint"})
    writer({"type": "actions", "options": ["human", "ticket"], "reason": "complaint"})
    return {
        "reply_text": COMPLAINT_REPLY,
        "messages": [AIMessage(content=COMPLAINT_REPLY)],
        "turn_messages": [AIMessage(content=COMPLAINT_REPLY)],
        "suggested_actions": ["human", "ticket"],
    }


async def fallback_reply(state: ChatGraphState, config: RunnableConfig,
                         writer: StreamWriter) -> dict:
    """兜底出口(知识路证据闸拦截后):流拒答话术;仅当真在检索闸落了池
    (evidence_pooled=True,检索节点与 ch04 闸逐字同源解析 hint 得来)才补 low_conf
    信号帧——空关键词/工具超时等空证据源没落池,发帧即谎报「已入池」。"""
    thread_id = config["configurable"].get("thread_id")
    writer({"type": "reply", "text": FALLBACK_REPLY, "kind": "fallback"})
    if state.get("evidence_pooled"):
        writer({"type": "low_conf", "conversation_id": thread_id, "source": "retrieval_low_conf"})
    return {
        "reply_text": FALLBACK_REPLY,
        "messages": [AIMessage(content=FALLBACK_REPLY)],
        "turn_messages": [AIMessage(content=FALLBACK_REPLY)],
    }
