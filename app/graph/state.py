# app/graph/state.py
"""ch05 LangGraph 编排的地基:图状态 ChatGraphState、意图路由表、Toolkit 骨架。

编排原为手写服务类(ch02 ChatService,ch05 起退役),整体换成 StateGraph:节点只读写这份状态,
边与路由由后续任务在这套键名上组装。键名/类型是全章契约,后续节点任务逐字引用,
改动即漂移—— reducer 只配两条:messages 用 LangGraph 的 add_messages(对话历史
按消息语义合并),turn_messages 用 operator.add(本轮新产生的消息纯追加,落历史用)。

LowConfSink 原与 ch02 ChatService 的同名 Protocol 逐字一致;旧文件已退役删除,
本 Protocol 是唯一定义。
"""
import operator
from dataclasses import dataclass, field
from typing import Annotated, Protocol, TypedDict

from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from langgraph.graph.message import add_messages

# 低置信度落池通道(沿 ch04 落池通道签名;Callable 表达不了
# keyword-only 增参,用 Protocol 钉全签名)
class LowConfSink(Protocol):
    async def __call__(self, raw_question: str, source: str, reason: str,
                       conversation_id: int | str | None = None,
                       *, original_question: str | None = None) -> None: ...


class ChatGraphState(TypedDict):
    """一轮问答在图里流转的全部状态。总量型字段(agent_steps/agent_tokens)靠节点
    返回增量、reducer 由组装任务按需再配;其余可变字段节点直接整键覆盖。"""
    messages: Annotated[list[BaseMessage], add_messages]   # 全对话历史(add_messages 合并)
    user_message: str            # 用户本轮原话(检索闸/落池要原话,不取改写后的)
    resolved_question: str       # 改写归一后的检索问法
    intent: str | None           # 七类意图之一(INTENTS),未识别为 None
    route: str | None            # 路由标签(INTENT_ROUTES 的值),未路由为 None
    evidence: list[dict] | None  # query_faq 检索证据全集(角标 [n] 的来源)
    evidence_ok: bool | None     # 证据闸裁决:True 命中放行,False 拒答,None 未走知识路
    # 证据空时是否已在检索闸落池(仅闸拦=True;空关键词/工具超时等空证据源=False)
    # ——fallback_reply 的 low_conf 帧只在此为真时发,绝不谎报「已入池」
    evidence_pooled: bool | None
    reply_text: str | None       # 最终回复正文(出图前回写 messages 用)
    agent_steps: int             # 主力 Agent 的节点(LLM 调用)次数(成本观测)
    agent_tokens: int            # 主力 Agent 消耗的 token 数(成本观测)
    suggested_actions: list[str] # 建议动作(VALID_ACTIONS 的子集),由 suggest_actions 工具产出
    turn_messages: Annotated[list[BaseMessage], operator.add]  # 本轮新增消息(落历史用)


# 意图七类与路由表:意图 → 路由标签,路由标签 → 节点名(组装任务按这张表连条件边)。
# 知识路两件(商品咨询/退款退货)走检索;业务路三件(物流/订单/售后)交给工具型 Agent;
# 投诉走安抚模板;闲聊走轻松话术——两模板路都不进 LLM
INTENTS: list[str] = ["商品咨询", "退款退货", "物流", "订单", "售后", "投诉", "闲聊"]

INTENT_ROUTES: dict[str, str] = {
    "商品咨询": "knowledge",
    "退款退货": "knowledge",
    "物流": "business",
    "订单": "business",
    "售后": "business",
    "投诉": "complaint",
    "闲聊": "chitchat",
}

ROUTE_NODES: dict[str, str] = {
    "knowledge": "retrieve_knowledge",
    "business": "agent",
    "complaint": "complaint_reply",
    "chitchat": "chitchat_reply",
}


@dataclass
class Toolkit:
    """主力 Agent 的工具包(Task 5 装配):业务三件套必带;query_faq 只在知识路
    动态挂上;low_conf_sink 沿用 ch04 落池通道,None = 不落池(单测形态)。"""
    business_tools: list = field(default_factory=list)
    query_faq: BaseTool | None = None
    low_conf_sink: LowConfSink | None = None
