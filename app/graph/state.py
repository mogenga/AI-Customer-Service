# app/graph/state.py
"""ch05 LangGraph 编排的地基:图状态 ChatGraphState、意图路由表、Toolkit 骨架。

编排原为手写服务类(ch02 ChatService,ch05 起退役),整体换成 StateGraph:节点只读写这份状态,
边与路由由后续任务在这套键名上组装。键名/类型是全章契约,后续节点任务逐字引用,
改动即漂移—— reducer 只配两条:messages 用 LangGraph 的 add_messages(对话历史
按消息语义合并),turn_messages 用 operator.add(本轮新产生的消息纯追加,落历史用)。

ch06 起状态扩到二十键:新增七键 = 意图置信度 intent_confidence + 售后子流程六键
(after_sales_scope/order_id/order_data/order_lookup_ok/expanded_queries/
after_sales_cancelled);ch07 起再扩到二十三键:assemble_ctx 产 ctx 三键
(ctx_summary/model_history/ctx_meta,整键覆盖、无 reducer);ch08 再扩到二十四键:
pending_write_tool_call(tools 节点暂存的待确认写调用,无 reducer,整键覆盖;确认/取消后
置 None);ch09 再扩到二十五键:evidence_confidence(图级闸的证据置信度,无 reducer,
整键覆盖)——服务层每轮 input 必须显式给全二十五键。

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
# keyword-only 增参,用 Protocol 钉全签名)。返回 bool:True = 行已入库,
# False = best-effort 吞掉的插入失败——消费方据此决定能否说「已入池」。
class LowConfSink(Protocol):
    async def __call__(self, raw_question: str, source: str, reason: str,
                       conversation_id: int | str | None = None,
                       *, original_question: str | None = None,
                       retrieved_chunks: list[dict] | None = None) -> bool: ...


class ChatGraphState(TypedDict):
    """一轮问答在图里流转的全部状态。总量型字段(agent_steps/agent_tokens)靠节点
    返回增量、reducer 由组装任务按需再配;其余可变字段节点直接整键覆盖。"""
    messages: Annotated[list[BaseMessage], add_messages]   # 全对话历史(add_messages 合并)
    user_message: str            # 用户本轮原话(检索闸/落池要原话,不取改写后的)
    resolved_question: str       # 改写归一后的检索问法
    intent: str | None           # 八类意图之一(INTENTS),未识别为 None
    intent_confidence: float | None  # 意图置信度;解析失败/兜底为 0.0
    route: str | None            # 路由标签(INTENT_ROUTES 的值),未路由为 None
    evidence: list[dict] | None  # query_faq 检索证据全集(角标 [n] 的来源)
    evidence_ok: bool | None     # 证据闸裁决:True 命中放行,False 拒答,None 未走知识路
    # 证据空时是否已在检索闸落池(仅闸拦=True;空关键词/工具超时等空证据源=False)
    # ——fallback_reply 的 low_conf 帧只在此为真时发,绝不谎报「已入池」
    evidence_pooled: bool | None
    evidence_confidence: float | None  # 图级闸算出的证据置信度(ch09);空证据/未走知识路 None
    reply_text: str | None       # 最终回复正文(出图前回写 messages 用)
    agent_steps: int             # 主力 Agent 的节点(LLM 调用)次数(成本观测)
    agent_tokens: int            # 主力 Agent 消耗的 token 数(成本观测)
    suggested_actions: list[str] # 建议动作(VALID_ACTIONS 的子集),由 suggest_actions 工具产出
    turn_messages: Annotated[list[BaseMessage], operator.add]  # 本轮新增消息(落历史用)
    # ── ch06:售后确定性子流程 ──
    after_sales_scope: str | None    # 售后范围:order(针对具体订单)/ policy(纯政策咨询)
    order_id: str | None             # 槽位订单号(resolve 提取或用户点选回填)
    order_data: dict | None          # query_order 出参(查到时)
    order_lookup_ok: bool | None     # 订单是否查到(False = 不存在/查询失败)
    expanded_queries: list[str]      # Query 扩写结果(观测/评估)
    after_sales_cancelled: bool | None  # 用户在订单卡片上取消选择(True → 走取消出口)
    # ── ch07:三层上下文组装产物(assemble_ctx 产,预处理/agent 消费)──
    ctx_summary: str                  # 层 3 梗概投影全文(空串 = 无梗概)
    model_history: list[BaseMessage]  # 层 2 半压渲染 + 层 1 原文 + 本轮在途(agent 滑窗源)
    ctx_meta: dict                    # 观测:summary_upto/layer1_from/layer1_tokens/
                                      # layer2_tokens/demoted/summary_fired
    # ── ch08:写工具确认流 ──
    pending_write_tool_call: dict | None  # tools 节点暂存的待确认写调用(整键覆盖,无 reducer)


# 意图八类与路由表:意图 → 路由标签,路由标签 → 节点名(组装任务按这张表连条件边)。
# 知识路两件(商品咨询/其他)走检索;业务路两件(物流/订单)交给工具型 Agent;
# 退款退货/售后走售后确定性子流程;投诉走安抚模板;闲聊走轻松话术——
# 两模板路都不进 LLM。「其他」是第八类兜底:怪问题/超范围/解析失败都归它,
# 走知识路,由证据闸保护
INTENTS: list[str] = ["商品咨询", "退款退货", "物流", "订单", "售后", "投诉", "闲聊", "其他"]

INTENT_ROUTES: dict[str, str] = {
    "商品咨询": "knowledge",
    "退款退货": "after_sales",
    "物流": "business",
    "订单": "business",
    "售后": "after_sales",
    "投诉": "complaint",
    "闲聊": "chitchat",
    "其他": "knowledge",
}

ROUTE_NODES: dict[str, str] = {
    "knowledge": "retrieve_knowledge",
    "business": "agent",
    "after_sales": "after_sales_slot",
    "complaint": "complaint_reply",
    "chitchat": "chitchat_reply",
}


@dataclass
class Toolkit:
    """主力 Agent 的工具包(Task 5 装配):business_tools 来自工具清单(ch08 起 =
    内置插件 + MCP,装配见 app/tools/__init__.py);query_faq 只在知识路
    动态挂上;low_conf_sink 沿用 ch04 落池通道,None = 不落池(单测形态)。

    ch06 尾部追加两个可选字段(位置参 Toolkit([], None, None) 保持兼容):
    after_sales_retrieve 是多查询政策检索工具,order_options 是订单卡片候选
    (服务层/装配层每轮注入)。ch08 再尾部追加 tool_specs(name → ToolSpec):
    执行引擎判读写/参数校验/审计来源靠它,business_tools 与它同源同序。"""
    business_tools: list = field(default_factory=list)
    query_faq: BaseTool | None = None
    low_conf_sink: LowConfSink | None = None
    after_sales_retrieve: BaseTool | None = None
    order_options: list[dict] | None = None
    tool_specs: dict | None = None
