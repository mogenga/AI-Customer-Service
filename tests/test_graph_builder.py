# tests/test_graph_builder.py
"""build_graph 整机端到端(Task 7):七节点三条件边四出口首次连跑,钉 spec §3 拓扑。

五个场景用例覆盖四条出口:闲聊(ainvoke 看终态+store 历史)、投诉(astream custom 收
事件帧钉 reply→actions 次序)、知识路证据闸拦截(兜底话术,agent 不沾边)、知识路放行
(证据进 system、答案引角标)、业务路多步 ReAct 环(两假工具三步收敛)。

钉死的是整机拓扑与节点衔接语义,不掺真模型/真外呼:意图与 agent 分别喂
ScriptedChatModel(build_graph 有 intent_llm 参,两 fake 各管一段,scripted 无跨段次序
耦合),工具/落池通道用 @tool/闭包假件(先例:tests/test_graph_agent.py)。
事件断言经 `astream(stream_mode="custom")` 收集——实测(langgraph 1.2.11)单字符串
stream_mode 下 chunk 即 writer 载荷本身(bare dict,无 {"type":"custom","data":…} 包装)。
"""
import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.core.config import Settings
from app.graph.builder import build_graph
from app.graph.prompts import CHITCHAT_REPLY, COMPLAINT_REPLY, FALLBACK_REPLY
from app.graph.state import Toolkit
from app.services.session_store import InMemorySessionStore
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
    """input 显式给全十二键(ChatGraphState 逐键类型初值;Task 8 服务层同款)。"""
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


def make_fake_query_faq(payload: str):
    """@tool 包固定出参假检索(先例:tests/test_graph_retrieval.py 同调用面)。"""

    @tool
    async def fake_query_faq(keyword: str, category: str = "") -> str:
        """固定出参的假检索工具(单测用)。"""
        return payload

    return fake_query_faq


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
    # 证据端到端进了 agent 的 system prompt(检索→闸→agent 注入全链打通)
    sys_msg = agent_model.seen[0][0]
    assert isinstance(sys_msg, SystemMessage)
    assert "7 天无理由退货" in sys_msg.content and "0.87" in sys_msg.content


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
