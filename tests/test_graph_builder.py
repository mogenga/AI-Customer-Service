# tests/test_graph_builder.py
"""build_graph 整机端到端:ch06 拓扑(预处理/意图路由 + 售后确定性子流程内联)连跑钉 spec §3。

ch05 五场景覆盖四条出口:闲聊(ainvoke 看终态+store 历史)、投诉(astream custom 收
事件帧钉 reply→actions 次序)、知识路证据闸拦截(兜底话术,agent 不沾边)、知识路放行
(证据进背景块 Human——ch07 D6,system 纯人设、答案引角标)、业务路多步 ReAct 环
(两假工具三步收敛)。
ch06 六场景钉售后两分支:纯政策(policy → 知识路 sources)、订单相关有单号(取单→
多查询检索→售后 Agent 只绑 suggest_actions、refund 事件带 order_id)、订单相关无单号
(首跑停在订单卡片 __interrupt__,resume 续跑恰落一轮)、取消(固定话术出口)、
怪问题(其他 → 知识路不变)、resolve_llm 注入(消解补全实体后槽位直达取单);
另钉 expand_llm 注入的扩写查询面。

钉死的是整机拓扑与节点衔接语义,不掺真模型/真外呼:意图/消解/扩写/agent 各喂
ScriptedChatModel(build_graph 注入参分喂,scripted 无跨段次序耦合),工具/落池通道用
@tool/闭包假件(先例:tests/test_graph_agent.py)。
事件断言经 `astream(stream_mode="custom")` 收集——实测(langgraph 1.2.11)单字符串
stream_mode 下 chunk 即 writer 载荷本身(bare dict,无 {"type":"custom","data":…} 包装);
interrupt 断言用 `stream_mode=["custom","updates"]`,updates 流的 __interrupt__ 由
服务层翻译成 order_options 帧(节点不发卡片)。
"""
import json
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.types import Command

import app.graph.nodes.agent as agent_mod
from app.core.config import Settings
from app.graph.builder import build_graph
from app.graph.prompts import (
    AFTER_SALES_CANCEL_REPLY,
    AGENT_KNOWLEDGE_SYSTEM_PROMPT,
    CHITCHAT_REPLY,
    COMPLAINT_REPLY,
    FALLBACK_REPLY,
)
from app.graph.state import Toolkit
from app.services.session_store import InMemorySessionStore
from app.tools.catalog import ToolSpec
from tests.fakes import ScriptedChatModel


def _settings(**over) -> Settings:
    kw = {
        "_env_file": None,  # 屏蔽 .env:单测封闭(先例:tests/test_graph_agent.py)
        "llm_base_url": "https://api.test/v1",
        "llm_api_key": "sk-test",
        "llm_model": "test-model",
    }
    kw.update(over)
    return Settings(**kw)


def _input(message: str) -> dict:
    """input 显式给全 ChatGraphState 键(ChatGraphState 逐键类型初值;Task 8 服务层同款)。"""
    return {
        "messages": [HumanMessage(message)],
        "user_message": message,
        "resolved_question": "",
        "intent": None,
        "route": None,
        "evidence": None,
        "evidence_ok": None,
        "reply_text": None,
        "agent_steps": 0,
        "agent_tokens": 0,
        "suggested_actions": [],
        "turn_messages": [],
        # ch08 写工具确认流的暂存位(服务层 chat_input 同款;无 reducer,确认/取消后清空)
        "pending_write_tool_call": None,
    }


def _config(toolkit: Toolkit, cid: str = "88") -> RunnableConfig:
    return {"configurable": {"thread_id": cid, "toolkit": toolkit}}


def _make_graph(intent_json: str, agent_scripted: list[AIMessage] | None = None):
    """整机图 + 双 fake 模型:intent_model 只接意图一调(_generate 消费 scripted),
    agent_model 只接 agent 各步(_astream 消费 scripted);build_graph 用 intent_llm 参分喂。
    checkpointer 不传走缺省 InMemorySaver(逐用例新图,互不污染)。"""
    intent_model = ScriptedChatModel(scripted=[AIMessage(content=intent_json)])
    agent_model = ScriptedChatModel(scripted=list(agent_scripted or []))
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(),
                        store=store, intent_llm=intent_model)
    return graph, intent_model, agent_model, store


def _after_sales_graph(agent_scripted: list[AIMessage] | None = None, *,
                       intent_json: str = '{"intent": "退款退货", "confidence": 0.9}',
                       resolve_model=None, expand_model=None):
    """售后场景整机图:意图默认退款退货(走售后子流程),resolve/expand 可选注入
    各自的 ScriptedChatModel(None = build_graph 对应注入参缺省形态)。"""
    intent_model = ScriptedChatModel(scripted=[AIMessage(content=intent_json)])
    agent_model = ScriptedChatModel(scripted=list(agent_scripted or []))
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(), store=store,
                        intent_llm=intent_model, resolve_llm=resolve_model,
                        expand_llm=expand_model)
    return graph, intent_model, agent_model, store


def make_fake_query_faq(payload: str):
    """@tool 包固定出参假检索(先例:tests/test_graph_retrieval.py 同调用面)。"""

    @tool
    async def fake_query_faq(keyword: str, category: str = "") -> str:
        """固定出参的假检索工具(单测用)。"""
        return payload

    return fake_query_faq


def make_fake_after_sales_retrieve(payload: str):
    """固定出参的多查询假检索:记录每次收到的 queries(调用面观测点)。"""
    calls: list[list[str]] = []

    @tool("after_sales_retrieve")
    async def fake_after_sales_retrieve(queries: list[str]) -> str:
        """多查询政策检索(单测假件)。"""
        calls.append(list(queries))
        return payload

    return fake_after_sales_retrieve, calls


@tool("query_order")
async def fake_query_order(order_id: str) -> str:
    """查询订单(单测假件)。"""
    return json.dumps({"order_id": order_id, "status": "已发货"}, ensure_ascii=False)


@tool("query_logistics")
async def fake_query_logistics(order_id: str) -> str:
    """查询物流(单测假件)。"""
    return json.dumps({"order_id": order_id, "status": "派送中", "eta": "今日 18 点前"},
                      ensure_ascii=False)


async def test_chitchat_end_to_end():
    graph, intent_model, agent_model, store = _make_graph('{"intent": "闲聊", "confidence": 0.9}')
    result = await graph.ainvoke(_input("在吗,随便聊聊"), _config(Toolkit([], None, None)))

    assert result["intent"] == "闲聊"
    assert result["route"] == "chitchat"
    assert result["reply_text"] == CHITCHAT_REPLY
    # agent 未执行:意图一调消费完 scripted,agent fake 全程零调用零绑工具
    assert intent_model.scripted == []
    assert agent_model.seen == [] and agent_model.binds == []
    # store 历史 = 本轮 [human, AI(reply)]
    history = await store.get_history("88")
    assert [type(m).__name__ for m in history] == ["HumanMessage", "AIMessage"]
    assert history[-1].content == CHITCHAT_REPLY


async def test_complaint_end_to_end():
    graph, intent_model, agent_model, _ = _make_graph('{"intent": "投诉", "confidence": 0.9}')
    config = _config(Toolkit([], None, None))
    events: list[dict] = []
    async for chunk in graph.astream(_input("你们这服务太差了,我要投诉"), config,
                                     stream_mode="custom"):
        events.append(chunk)

    # 事件帧序:先 reply 正文帧,再 actions 帧(bare dict,实测解包形态见模块 docstring)
    assert [e["type"] for e in events] == ["reply", "actions"]
    assert events[0] == {"type": "reply", "text": COMPLAINT_REPLY, "kind": "complaint"}
    assert events[1] == {"type": "actions", "options": ["human", "ticket"], "reason": "complaint"}
    assert agent_model.seen == [] and agent_model.binds == []

    snapshot = await graph.aget_state(config)
    assert snapshot.values["suggested_actions"] == ["human", "ticket"]
    assert snapshot.values["reply_text"] == COMPLAINT_REPLY


async def test_knowledge_blocked_end_to_end():
    query_faq = make_fake_query_faq('{"hint": "检索证据不足,请告知用户暂无法回答"}')
    graph, intent_model, agent_model, _ = _make_graph('{"intent": "商品咨询", "confidence": 0.9}')
    result = await graph.ainvoke(_input("代写论文能做吗"), _config(Toolkit([], query_faq, None)))

    assert result["intent"] == "商品咨询"
    assert result["evidence"] == []
    assert result["evidence_ok"] is False
    assert result["reply_text"] == FALLBACK_REPLY
    # 闸拦下不进 Agent
    assert agent_model.seen == [] and agent_model.binds == []


async def test_knowledge_pass_end_to_end():
    evidence = [{"question": "退货政策是什么", "answer": "7 天无理由退货", "score": 0.87}]
    query_faq = make_fake_query_faq(json.dumps({"results": evidence}, ensure_ascii=False))
    graph, intent_model, agent_model, _ = _make_graph(
        '{"intent": "商品咨询", "confidence": 0.9}',
        [AIMessage(content="咱家支持 7 天无理由退货,亲~ [1]")])
    result = await graph.ainvoke(_input("退货政策是什么"), _config(Toolkit([], query_faq, None)))

    assert result["evidence_ok"] is True
    final = result["messages"][-1]
    assert isinstance(final, AIMessage)
    assert "7 天无理由退货" in final.content and "[1]" in final.content
    # 证据端到端进了 agent 的背景块 Human(ch07 D6:system 纯人设,检索→闸→agent 全链打通)
    sys_msg = agent_model.seen[0][0]
    assert isinstance(sys_msg, SystemMessage)
    assert sys_msg.content == AGENT_KNOWLEDGE_SYSTEM_PROMPT
    block = agent_model.seen[0][-1]
    assert isinstance(block, HumanMessage)
    assert "7 天无理由退货" in block.content and "0.87" in block.content


async def test_intent_llm_defaults_to_llm():
    """intent_llm 缺省分支(T7 评审 Minor ①):不传 intent_llm 时意图与主力 Agent
    共用同一模型,scripted 消费次序 = 意图 JSON → 回复。次序若颠倒,意图解析会落
    「其他」兜底、回复文本进不了最终消息,两处断言都会当场翻车。"""
    model = ScriptedChatModel(scripted=[
        AIMessage(content='{"intent": "物流", "confidence": 0.9}'),
        AIMessage(content="您的订单 1001 已发货,预计今日送达~"),
    ])
    store = InMemorySessionStore()
    graph = build_graph(llm=model, settings=_settings(), store=store)  # intent_llm 缺省
    result = await graph.ainvoke(_input("订单 1001 到哪了"), _config(Toolkit([], None, None)))

    assert result["intent"] == "物流"
    final = result["messages"][-1]
    assert isinstance(final, AIMessage)
    assert final.content == "您的订单 1001 已发货,预计今日送达~"
    assert model.scripted == []   # 同一模型按拓扑次序消费完两段,无余量


async def test_business_multi_step_end_to_end():
    agent_scripted = [
        AIMessage(content="", tool_calls=[
            {"name": "query_order", "args": {"order_id": "1001"}, "id": "call_1"}]),
        AIMessage(content="", tool_calls=[
            {"name": "query_logistics", "args": {"order_id": "1001"}, "id": "call_2"}]),
        AIMessage(content="您的订单 1001 已发货,包裹正在派送途中,预计今日 18 点前送达~"),
    ]
    graph, intent_model, agent_model, _ = _make_graph('{"intent": "物流", "confidence": 0.9}', agent_scripted)
    result = await graph.ainvoke(_input("订单 1001 到哪了"),
                                 _config(Toolkit([fake_query_order, fake_query_logistics], None, None)))

    assert result["intent"] == "物流"
    assert result["agent_steps"] == 3   # 两次 tool_calls + 一次收敛
    assert [type(m).__name__ for m in result["messages"]] == [
        "HumanMessage", "AIMessage", "ToolMessage", "AIMessage", "ToolMessage", "AIMessage"]
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 2
    assert "已发货" in tool_msgs[0].content
    assert "派送中" in tool_msgs[1].content
    final = result["messages"][-1]
    assert isinstance(final, AIMessage) and not final.tool_calls
    assert final.content.startswith("您的订单 1001 已发货")


# ── ch06:售后确定性子流程两分支(spec §3 拓扑) ────────────────────────────

async def test_after_sales_policy_scope_takes_knowledge_path():
    """①纯政策问法:「退货政策是什么」→ policy → 普通知识路(sources 帧打头 + agent
    带证据收敛),不弹订单卡片、不查单。"""
    evidence = [{"question": "退货政策", "answer": "7 天无理由退货", "score": 0.87, "n": 1}]
    query_faq = make_fake_query_faq(json.dumps({"results": evidence}, ensure_ascii=False))
    graph, _, agent_model, _ = _after_sales_graph([AIMessage(content="咱家支持 7 天无理由退货~ [1]")])
    config = _config(Toolkit([], query_faq, None))
    events: list[dict] = []
    async for chunk in graph.astream(_input("退货政策是什么"), config, stream_mode="custom"):
        events.append(chunk)

    # 政策路走检索节点:sources 帧打头,证据进 agent system,答案引角标
    assert events[0] == {"type": "sources", "conversation_id": "88", "items": evidence}
    snapshot = await graph.aget_state(config)
    assert snapshot.next == ()                      # 正常走完,零待定中断(没弹卡片)
    state = snapshot.values
    assert state["after_sales_scope"] == "policy" and state["order_id"] is None
    assert state["evidence_ok"] is True
    assert "7 天无理由退货" in state["messages"][-1].content
    sys_msg = agent_model.seen[0][0]
    assert isinstance(sys_msg, SystemMessage)
    block = agent_model.seen[0][-1]
    assert isinstance(block, HumanMessage)
    assert "0.87" in block.content                  # 证据块注入背景块(售后路同一套渲染)


async def test_after_sales_order_with_id_fetch_retrieves_and_binds_full_list_for_after_sales():
    """②订单相关有单号:「订单 1001 能退吗」→ 取单(query_order 出参进 order_data)
    → after_sales_retrieve 多查询检索(expand_llm 缺省 = 单查询原话)→ 售后 Agent
    绑全清单 + suggest_actions(ch08 D16 修订);refund 动作事件附 order_id(spec §6.1)。"""
    evidence = [{"question": "七天无理由退货条件", "answer": "签收后 7 天内可退", "score": 0.91, "n": 1}]
    asr_tool, asr_calls = make_fake_after_sales_retrieve(
        json.dumps({"results": evidence}, ensure_ascii=False))
    agent_scripted = [
        AIMessage(content="", tool_calls=[
            {"name": "suggest_actions", "args": {"options": ["refund"]}, "id": "call_1"}]),
        AIMessage(content="订单 1001 签收未满 7 天,支持无理由退货,已为您打开退款入口 [1]"),
    ]
    graph, _, agent_model, _ = _after_sales_graph(agent_scripted)
    toolkit = Toolkit(business_tools=[fake_query_order], after_sales_retrieve=asr_tool)
    config = _config(toolkit)
    events: list[dict] = []
    async for chunk in graph.astream(_input("订单 1001 能退吗"), config, stream_mode="custom"):
        events.append(chunk)

    state = (await graph.aget_state(config)).values
    # 取单:槽位单号进 fetch,query_order 出参落 order_data
    assert state["after_sales_scope"] == "order" and state["order_id"] == "1001"
    assert state["order_lookup_ok"] is True
    assert state["order_data"]["status"] == "已发货"
    # 检索:expand_llm None → 单查询 = 消解后原话;sources 帧与知识路同口径
    assert asr_calls == [["订单 1001 能退吗"]]
    assert state["expanded_queries"] == ["订单 1001 能退吗"]
    assert events[0] == {"type": "sources", "conversation_id": "88", "items": evidence}
    # 绑定面(ch08 D16):售后路同样绑全清单 + suggest_actions,只读工具可达
    assert [t.name for t in agent_model.binds[0]] == ["query_order", "suggest_actions"]
    actions = [e for e in events if e["type"] == "actions"]
    assert actions == [{"type": "actions", "options": ["refund"], "reason": "agent",
                        "order_id": "1001"}]


async def test_after_sales_order_without_id_interrupts_then_resumes():
    """③订单相关无单号:「我想退货」→ 首跑停在订单卡片(updates 流 __interrupt__,
    payload 形状即 interrupt value),store 零落库;resume 点选 1002 续跑,store 恰
    落本轮 [Human, AI] 一轮(spec §3:中断轮不走 log_turn)。"""
    evidence = [{"question": "退货条件", "answer": "签收后 7 天内可退", "score": 0.9, "n": 1}]
    asr_tool, asr_calls = make_fake_after_sales_retrieve(
        json.dumps({"results": evidence}, ensure_ascii=False))
    graph, _, agent_model, store = _after_sales_graph(
        [AIMessage(content="订单 1002 支持七天无理由退货 [1]")])
    options = [
        {"order_id": "1001", "title": "真无线降噪耳机", "status": "已签收",
         "amount": "¥599.00", "signed_at": "2026-10-15 14:30"},
        {"order_id": "1002", "title": "104键机械键盘", "status": "运输中",
         "amount": "¥658.00", "signed_at": None},
    ]
    toolkit = Toolkit(business_tools=[fake_query_order], after_sales_retrieve=asr_tool,
                      order_options=options)
    config = _config(toolkit)

    interrupt_values: list[dict] = []
    async for mode, chunk in graph.astream(_input("我想退货"), config,
                                           stream_mode=["custom", "updates"]):
        if mode == "updates" and "__interrupt__" in chunk:
            (intr,) = chunk["__interrupt__"]
            interrupt_values.append(intr.value)

    # 首跑只停在订单卡片:候选来自 toolkit.order_options,服务层原样翻译成 SSE
    assert interrupt_values == [{"type": "order_options", "items": options}]
    assert await store.get_history("88") == []      # 未到 log_turn,零落库
    assert agent_model.binds == []                  # agent 未跑

    result = await graph.ainvoke(Command(resume={"order_id": "1002"}), config)
    assert result["order_id"] == "1002" and result["order_lookup_ok"] is True
    assert asr_calls == [["我想退货"]]              # resume 后检索用原话(expand 缺省)
    history = await store.get_history("88")
    assert [type(m).__name__ for m in history] == ["HumanMessage", "AIMessage"]
    assert history[-1].content == "订单 1002 支持七天无理由退货 [1]"


async def test_after_sales_cancel_resume_replies_fixed_text():
    """④取消:resume {"cancelled": true} → 固定话术出口(kind=after_sales_cancelled,
    不进 LLM),log_turn 落 [Human, AI(取消话术)] 一轮。"""
    graph, _, agent_model, store = _after_sales_graph([])
    toolkit = Toolkit(order_options=[{"order_id": "1001", "title": "真无线降噪耳机"}])
    config = _config(toolkit)
    async for _ in graph.astream(_input("我想退货"), config, stream_mode="updates"):
        pass                                        # 首跑到订单卡片即停

    events: list[dict] = []
    async for _, chunk in graph.astream(Command(resume={"cancelled": True}), config,
                                        stream_mode=["custom"]):
        events.append(chunk)

    assert events == [{"type": "reply", "text": AFTER_SALES_CANCEL_REPLY,
                       "kind": "after_sales_cancelled"}]
    assert agent_model.binds == []                  # 取消出口不进 Agent
    history = await store.get_history("88")
    assert [type(m).__name__ for m in history] == ["HumanMessage", "AIMessage"]
    assert history[-1].content == AFTER_SALES_CANCEL_REPLY


async def test_other_intent_takes_knowledge_path_unchanged():
    """⑤怪问题 → 其他 → 知识路(ch05 形态不变):检索→闸→agent 知识 prompt,
    售后子流程零沾边。"""
    evidence = [{"question": "代写服务", "answer": "抱歉仅支持电商咨询", "score": 0.8, "n": 1}]
    query_faq = make_fake_query_faq(json.dumps({"results": evidence}, ensure_ascii=False))
    graph, _, agent_model, _ = _after_sales_graph(
        [AIMessage(content="抱歉,我只能回答电商购物相关的问题~ [1]")],
        intent_json='{"intent": "其他", "confidence": 0.75}')
    result = await graph.ainvoke(_input("帮我写一首诗"), _config(Toolkit([], query_faq, None)))

    assert result["intent"] == "其他" and result["route"] == "knowledge"
    assert result["evidence"] == evidence
    assert result.get("after_sales_scope") is None  # 槽位没跑,售后键零残留
    assert result.get("order_id") is None
    sys_msg = agent_model.seen[0][0]
    assert isinstance(sys_msg, SystemMessage)
    assert sys_msg.content.startswith(AGENT_KNOWLEDGE_SYSTEM_PROMPT)


async def test_resolve_llm_completes_entity_before_slot():
    """⑥resolve_llm 注入:指代消解把「它能退吗」补全成带单号的独立问法,槽位从消解
    问法抽出 1001 直达取单(不弹卡片),检索用消解后的问法,订单数据进售后 prompt。"""
    resolve_model = ScriptedChatModel(scripted=[AIMessage(
        content='{"resolved_question": "订单 1001 的耳机能退吗"}')])
    evidence = [{"question": "退货条件", "answer": "签收后 7 天内可退", "score": 0.9, "n": 1}]
    asr_tool, asr_calls = make_fake_after_sales_retrieve(
        json.dumps({"results": evidence}, ensure_ascii=False))
    graph, _, agent_model, _ = _after_sales_graph(
        [AIMessage(content="订单 1001 签收未满 7 天,可以退货 [1]")],
        resolve_model=resolve_model)
    toolkit = Toolkit(business_tools=[fake_query_order], after_sales_retrieve=asr_tool)
    result = await graph.ainvoke(_input("它能退吗"), _config(toolkit))

    assert result["resolved_question"] == "订单 1001 的耳机能退吗"
    assert result["after_sales_scope"] == "order" and result["order_id"] == "1001"
    assert asr_calls == [["订单 1001 的耳机能退吗"]]
    sys_msg = agent_model.seen[0][0]
    assert isinstance(sys_msg, SystemMessage)
    block = agent_model.seen[0][-1]
    assert isinstance(block, HumanMessage)
    assert "1001" in block.content                  # 消解→槽位→取单→背景块注入全链打通


async def test_after_sales_retrieve_uses_expand_llm_queries():
    """expand_llm 注入:扩写出的多条查询原样交 after_sales_retrieve 工具多路检索。"""
    expand_model = ScriptedChatModel(scripted=[AIMessage(content=json.dumps(
        {"queries": ["七天无理由退货条件", "退货运费谁承担"]}, ensure_ascii=False))])
    evidence = [{"question": "退货条件", "answer": "签收后 7 天内可退", "score": 0.9, "n": 1}]
    asr_tool, asr_calls = make_fake_after_sales_retrieve(
        json.dumps({"results": evidence}, ensure_ascii=False))
    graph, _, _, _ = _after_sales_graph([AIMessage(content="可以退货 [1]")],
                                        expand_model=expand_model)
    toolkit = Toolkit(business_tools=[fake_query_order], after_sales_retrieve=asr_tool)
    result = await graph.ainvoke(_input("订单 1001 能退吗"), _config(toolkit))

    assert asr_calls == [["七天无理由退货条件", "退货运费谁承担"]]
    assert result["expanded_queries"] == ["七天无理由退货条件", "退货运费谁承担"]


# ── ch07:拓扑首站 assemble_ctx(spec §3)────────────────────────────────────

def test_assemble_ctx_is_start_station():
    """ch07 拓扑:assemble_ctx 节点在场且 START→assemble_ctx→resolve_ctx
    (读锚点/投影/摘要表、分层降级触发归它,原 ch06 拓扑不变)。"""
    graph, _, _, _ = _make_graph('{"intent": "闲聊", "confidence": 0.9}')
    drawable = graph.get_graph()
    assert "assemble_ctx" in drawable.nodes
    edges = {(e.source, e.target) for e in drawable.edges}
    assert ("__start__", "assemble_ctx") in edges
    assert ("assemble_ctx", "resolve_ctx") in edges


# ── ch08 Task 7:写工具确认流(tools → ticket_confirm → agent)────────────────

@tool("create_ticket")
async def fake_create_ticket(description: str,
                             ticket_type: Literal["售后", "投诉", "咨询"]) -> str:
    """创建人工工单(单测假件;kind=write 由 ToolSpec 标)。"""
    return json.dumps({"ticket_no": "TK-1001", "status": "待处理"}, ensure_ascii=False)


def _write_toolkit() -> Toolkit:
    """业务工具面:只读 query_order + 写 create_ticket,spec 标清 kind(引擎权限门靠它)。"""
    specs = {s.name: s for s in (ToolSpec.make(fake_query_order),
                                 ToolSpec.make(fake_create_ticket, kind="write"))}
    return Toolkit(business_tools=[fake_query_order, fake_create_ticket], tool_specs=specs)


def _patch_interrupt(monkeypatch, resume):
    """ticket_confirm 的 interrupt 注入口(先例:tests/test_graph_after_sales.py)。"""
    calls: list = []

    def fake_interrupt(value):
        calls.append(value)
        return resume

    monkeypatch.setattr(agent_mod, "_interrupt", fake_interrupt)
    return calls


async def test_write_tool_interrupts_ticket_preview_then_resumes_to_agent(monkeypatch):
    """写调用 → tools 暂存 → ticket_confirm interrupt 预览卡(agent 不跑)→ resume
    {"confirmed": True} 经引擎执行建单 → agent 拿回执收敛,log_turn 落整轮一轮。"""
    agent_scripted = [
        AIMessage(content="", tool_calls=[
            {"name": "create_ticket", "args": {"description": "耳机坏了,要换新",
                                              "ticket_type": "售后"}, "id": "call_2"}]),
        AIMessage(content="已为您提交工单 TK-1001,人工客服会尽快联系您~"),
    ]
    graph, _, agent_model, store = _make_graph('{"intent": "订单", "confidence": 0.9}',
                                              agent_scripted)
    config = _config(_write_toolkit())

    interrupt_values: list[dict] = []
    async for mode, chunk in graph.astream(_input("帮我建个工单,耳机坏了"), config,
                                           stream_mode=["custom", "updates"]):
        if mode == "updates" and "__interrupt__" in chunk:
            (intr,) = chunk["__interrupt__"]
            interrupt_values.append(intr.value)

    # 首跑停在预览卡:payload 由 pending 写调用的参数拼,agent 零落库、只跑过第一步
    assert interrupt_values == [{"type": "ticket_preview", "ticket_type": "售后",
                                 "description": "耳机坏了,要换新"}]
    snapshot = await graph.aget_state(config)
    assert snapshot.next == ("ticket_confirm",)
    assert snapshot.values["pending_write_tool_call"]["name"] == "create_ticket"
    assert await store.get_history("88") == []
    assert len(agent_model.seen) == 1

    result = await graph.ainvoke(Command(resume={"confirmed": True}), config)

    assert result["pending_write_tool_call"] is None
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "call_2"
    assert "TK-1001" in tool_msgs[0].content            # 引擎真执行了建单
    final = result["messages"][-1]
    assert isinstance(final, AIMessage) and not final.tool_calls
    assert final.content.startswith("已为您提交工单")
    history = await store.get_history("88")
    assert [type(m).__name__ for m in history] == ["HumanMessage", "AIMessage"]
    assert history[-1].content.startswith("已为您提交工单")


async def test_write_tool_cancel_resume_fills_cancel_receipt(monkeypatch):
    """resume {"confirmed": False}(前端取消)→ 引擎权限拒绝回执被覆写成取消话术,
    agent 拿回执继续,写工具本体零调用(不建单)。"""
    agent_scripted = [
        AIMessage(content="", tool_calls=[
            {"name": "create_ticket", "args": {"description": "耳机坏了,要换新",
                                              "ticket_type": "售后"}, "id": "call_2"}]),
        AIMessage(content="好的,已取消建单,有其他问题随时说~"),
    ]
    graph, _, _, _ = _make_graph('{"intent": "订单", "confidence": 0.9}',
                                 agent_scripted)
    config = _config(_write_toolkit())
    async for _ in graph.astream(_input("帮我建个工单,耳机坏了"), config,
                                 stream_mode="updates"):
        pass                                            # 首跑到预览卡即停

    result = await graph.ainvoke(Command(resume={"confirmed": False}), config)

    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.content for m in tool_msgs] == ["用户取消了本次建单,未创建工单"]
    assert result["pending_write_tool_call"] is None
    assert result["messages"][-1].content.startswith("好的,已取消建单")


async def test_build_graph_applies_callbacks_once_and_keeps_state(monkeypatch):
    """ch09 T10:D3——callbacks 非 None 时编译产物多一次 with_config({"callbacks": [...]})
    (与 settings 的 with_config 链式叠加,不替换);astream 一轮后 fake handler 至少收到
    一次 on_chain_start;aget_state 仍返回 StateSnapshot(checkpointer 不受影响)。"""
    from langchain_core.callbacks import BaseCallbackHandler

    class FakeHandler(BaseCallbackHandler):
        def __init__(self):
            self.runs: list[str] = []

        def on_chain_start(self, serialized, inputs, **kwargs):
            self.runs.append(str((serialized or {}).get("name") or kwargs.get("name")))

    handler = FakeHandler()
    intent_model = ScriptedChatModel(scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')])
    graph = build_graph(llm=ScriptedChatModel(scripted=[]), settings=_settings(),
                        store=InMemorySessionStore(), intent_llm=intent_model,
                        callbacks=[handler])
    config = _config(Toolkit([], None, None))
    result = await graph.ainvoke(_input("在吗"), config)

    assert result["intent"] == "闲聊"
    assert handler.runs                       # 回调真的经编译产物传进图运行
    snapshot = await graph.aget_state(config)
    assert snapshot.values["intent"] == "闲聊"  # checkpointer 照常工作(StateSnapshot)
    assert snapshot.next == ()


async def test_graph_without_callbacks_unchanged(monkeypatch):
    """callbacks=None(缺省):不调 with_config 挂回调——config 里没有 callbacks 键,
    settings 链照旧在(configurable.settings 仍见);行为与既有拓扑一致。"""
    from langgraph.pregel import Pregel

    calls: list[dict] = []
    real_with_config = Pregel.with_config

    def spy_with_config(self, config=None, **kwargs):
        calls.append(dict(config or {}))
        return real_with_config(self, config, **kwargs)

    monkeypatch.setattr(Pregel, "with_config", spy_with_config)
    settings = _settings()
    graph = build_graph(llm=ScriptedChatModel(scripted=[]), settings=settings,
                        store=InMemorySessionStore(),
                        intent_llm=ScriptedChatModel(scripted=[
                            AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')]))

    assert all("callbacks" not in cfg for cfg in calls)
    assert calls == [{"configurable": {"settings": settings}}]
    assert graph.config["configurable"]["settings"] is settings


async def test_graph_with_callbacks_chains_settings_config():
    """callbacks 形态下 settings 仍在编译产物 config 里(两次 with_config 合并,不替换)。"""
    from langchain_core.callbacks import BaseCallbackHandler

    handler = BaseCallbackHandler()
    settings = _settings()
    graph = build_graph(llm=ScriptedChatModel(scripted=[]), settings=settings,
                        store=InMemorySessionStore(), callbacks=[handler])

    assert graph.config["configurable"]["settings"] is settings
    assert graph.config["callbacks"] == [handler]


async def test_read_tool_round_trip_skips_ticket_confirm(monkeypatch):
    """只读调用不触发确认节点:tools →(route_after_tools)→ agent 直线回灌。"""
    calls = _patch_interrupt(monkeypatch, {"confirmed": True})
    agent_scripted = [
        AIMessage(content="", tool_calls=[
            {"name": "query_order", "args": {"order_id": "1001"}, "id": "call_1"}]),
        AIMessage(content="您的订单 1001 已发货~"),
    ]
    graph, _, _, _ = _make_graph('{"intent": "物流", "confidence": 0.9}', agent_scripted)
    result = await graph.ainvoke(_input("订单 1001 到哪了"), _config(_write_toolkit()))

    assert calls == []                                  # 确认节点没跑过
    assert result["pending_write_tool_call"] is None
    assert result["messages"][-1].content.startswith("您的订单 1001 已发货")
