# tests/test_graph_agent.py
"""ReAct 主力 Agent 单测:agent 节点(流式 delta/证据注入 system/双停止条件/自评闸落池)、
tools 节点(suggest_actions 控制工具拦截+合法过滤/真工具 running-done 事件)、route_after_agent
两向路由。

钉死的是编排语义,不掺真模型/真外呼:模型用 ScriptedChatModel(scripted 逐条回放,
binds/seen 双观测点),业务工具与落池通道用 @tool/闭包假件(先例:tests/test_graph_retrieval.py)。
多步循环用例手工串节点并模拟通道合并(messages=add_messages 纯追加、turn_messages=
operator.add、其余键 LastValue 覆盖),不进真图——拓扑连线由组装任务(Task 7)负责。
"""
import json
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.core.config import Settings
from app.graph.nodes.agent import (
    SUGGEST_ACTIONS_NAME,
    _SUGGEST_EMPTY_HINT,
    make_agent_node,
    make_tools_node,
    route_after_agent,
    suggest_actions,
)
from app.graph.prompts import (
    AGENT_AFTER_SALES_SYSTEM_PROMPT,
    AGENT_BUSINESS_SYSTEM_PROMPT,
    AGENT_KNOWLEDGE_SYSTEM_PROMPT,
)
from app.graph.state import Toolkit
from tests.fakes import ScriptedChatModel


def _settings(**over) -> Settings:
    kw = {
        "_env_file": None,  # 屏蔽 .env:单测封闭(先例:tests/test_config.py _base_kwargs)
        "llm_base_url": "https://api.test/v1",
        "llm_api_key": "sk-test",
        "llm_model": "test-model",
    }
    kw.update(over)
    return Settings(**kw)


def _config(toolkit: Toolkit, cid: str = "88") -> RunnableConfig:
    return {"configurable": {"toolkit": toolkit, "thread_id": cid}}


@tool("query_order")   # 显式钉名:scripted 申请单里的名字是 query_order,@tool 缺省会取函数名
async def fake_query_order(order_id: str) -> str:
    """查询订单(单测假件)。"""
    return json.dumps({"order_id": order_id, "status": "已发货"}, ensure_ascii=False)


def make_fake_sink():
    """落池假件:记下每次调用 (raw, source, reason, cid, original_question)。"""
    calls: list[tuple] = []

    async def sink(raw_question, source, reason, conversation_id=None, *, original_question=None):
        calls.append((raw_question, source, reason, conversation_id, original_question))

    sink.calls = calls
    return sink


def _merge(state: dict, out: dict) -> dict:
    """节点返回增量并进 state:messages/turn_messages 纯追加(对应 add_messages/operator.add
    语义),其余键整键覆盖(LastValue)——手工串多步用。"""
    s = dict(state)
    for key in ("messages", "turn_messages"):
        if key in out:
            s[key] = list(s.get(key) or []) + list(out[key])
    for k, v in out.items():
        if k not in ("messages", "turn_messages"):
            s[k] = v
    return s


async def test_agent_streams_deltas_and_returns_final():
    # pieces 两段纯文本走真实分块流(每 chunk 一个 delta);scripted 路径留给 tool_calls 场景
    model = ScriptedChatModel(pieces=["您好，", "请问有什么可以帮您？"])
    node = make_agent_node(model, _settings())
    writer: list[dict] = []
    state = {"route": "business", "messages": [HumanMessage("在吗")],
             "agent_steps": 0, "agent_tokens": 0}
    out = await node(state, _config(Toolkit([], None, None)), writer.append)

    assert writer == [{"type": "delta", "content": "您好，"},
                      {"type": "delta", "content": "请问有什么可以帮您？"}]
    assert out["agent_steps"] == 1
    assert out["agent_tokens"] > 0
    assert len(out["messages"]) == 1
    assert isinstance(out["messages"][0], AIMessage)
    assert out["messages"][0].content == "您好，请问有什么可以帮您？"
    assert not out["messages"][0].tool_calls
    assert out["turn_messages"] == out["messages"]
    # 正常路径必绑工具:业务工具缺席时也带 suggest_actions(协调裁定:不含 query_faq)
    assert [t.name for t in model.binds[-1]] == [SUGGEST_ACTIONS_NAME]


async def test_agent_multi_step_loop():
    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[{"name": "query_order", "args": {"order_id": "1001"}, "id": "call_1"}]),
        AIMessage(content="您的订单 1001 已发货,注意查收~"),
    ])
    settings = _settings()
    node = make_agent_node(model, settings)
    tools_node = make_tools_node(settings)
    tk = Toolkit([fake_query_order], None, None)
    state: dict = {"route": "business", "messages": [HumanMessage("订单 1001 到哪了")],
                   "agent_steps": 0, "agent_tokens": 0}

    out1 = await node(state, _config(tk), [].append)
    state = _merge(state, out1)
    assert route_after_agent(state) == "tools"

    writer: list[dict] = []
    state = _merge(state, await tools_node(state, _config(tk), writer.append))
    assert [e["status"] for e in writer] == ["running", "done"]

    state = _merge(state, await node(state, _config(tk), [].append))
    assert route_after_agent(state) == "log_turn"

    # 序列:用户问题 + AIMessage(tool_calls) + ToolMessage + 最终 AIMessage
    assert [type(m).__name__ for m in state["messages"]] == [
        "HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert state["messages"][1].tool_calls[0]["name"] == "query_order"
    assert "已发货" in state["messages"][2].content
    assert state["messages"][3].content.startswith("您的订单")
    assert state["agent_steps"] == 2
    # 回灌观测:第二次调用把 ToolMessage 喂给了模型
    assert any(isinstance(m, ToolMessage) for m in model.seen[1])


async def test_agent_sanitizes_orphan_tool_calls_in_prompt_copy():
    """孤儿消毒(R1 Important/R2 更正):state 里 AI(tool_calls) 无回执(checkpointer
    断连残留形态)时,喂模型的副本里合成回执**紧跟孤儿 AI**(就地插入,R2 前的补尾
    会隔出本轮 Human、OpenAI 协议仍 400);只消毒副本,节点返回值零污染。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="订单已发货,请查收~")])
    node = make_agent_node(model, _settings())
    state = {"route": "business",
             "messages": [HumanMessage("订单 1001 到哪了"),
                          AIMessage(content="", tool_calls=[
                              {"name": "query_order", "args": {"order_id": "1001"}, "id": "call_x"}]),
                          HumanMessage("再问一次,订单 1001 到哪了")]}
    out = await node(state, _config(Toolkit([], None, None)), [].append)

    # 位置敏感断言:回执在孤儿 AI 之后、本轮 Human 之前([... AI(tc), Tool, Human])
    assert [type(m).__name__ for m in model.seen[0]] == [
        "SystemMessage", "HumanMessage", "AIMessage", "ToolMessage", "HumanMessage"]
    receipt = model.seen[0][3]
    assert receipt.tool_call_id == "call_x"
    assert receipt.content == '{"error": "cancelled"}'
    # 只动副本:节点产出仍是单条 AIMessage,消毒痕迹不进 state
    assert [type(m).__name__ for m in out["messages"]] == ["AIMessage"]

    # 多孤儿各自就地插:每个孤儿 AI 后各跟自己的回执
    model2 = ScriptedChatModel(scripted=[AIMessage(content="两单都已发货~")])
    node2 = make_agent_node(model2, _settings())
    state2 = {"route": "business",
              "messages": [HumanMessage("订单 1 到哪了"),
                           AIMessage(content="", tool_calls=[
                               {"name": "query_order", "args": {"order_id": "1"}, "id": "c1"}]),
                           HumanMessage("订单 2 到哪了"),
                           AIMessage(content="", tool_calls=[
                               {"name": "query_order", "args": {"order_id": "2"}, "id": "c2"}])]}
    await node2(state2, _config(Toolkit([], None, None)), [].append)
    assert [type(m).__name__ for m in model2.seen[0]] == [
        "SystemMessage", "HumanMessage", "AIMessage", "ToolMessage",
        "HumanMessage", "AIMessage", "ToolMessage"]
    assert [m.tool_call_id for m in model2.seen[0] if isinstance(m, ToolMessage)] == ["c1", "c2"]


async def test_agent_stops_binding_tools_at_step_limit():
    # 首步已耗(agent_steps=1 >= agent_max_steps=1)→ 业务工具全屏蔽,只绑 suggest_actions
    # 单工具强制收敛(F4:spec §5「不能答则明说并建议转人工」在超限时仍须可达)
    model = ScriptedChatModel(scripted=[AIMessage(content="步数已到上限,只能如实相告")])
    node = make_agent_node(model, _settings(agent_max_steps=1))
    tk = Toolkit([fake_query_order], None, None)
    state = {"route": "business", "messages": [HumanMessage("q")], "agent_steps": 1, "agent_tokens": 0}
    out = await node(state, _config(tk), [].append)

    bound = [t.name for t in model.binds[-1]]
    assert bound == [SUGGEST_ACTIONS_NAME]                             # 恰为单工具
    assert not set(bound) & {t.name for t in tk.business_tools}        # 业务工具不可达(收敛不变式)
    assert not out["messages"][0].tool_calls
    assert out["agent_steps"] == 2

    # 第二停止条件(token 预算触顶)同款:同样只留 suggest_actions
    model2 = ScriptedChatModel(scripted=[AIMessage(content="预算已到,如实相告")])
    node2 = make_agent_node(model2, _settings(agent_max_tokens=100))
    state2 = {"route": "business", "messages": [HumanMessage("q")], "agent_steps": 0, "agent_tokens": 100}
    await node2(state2, _config(tk), [].append)
    assert [t.name for t in model2.binds[-1]] == [SUGGEST_ACTIONS_NAME]


async def test_agent_knowledge_path_injects_evidence_into_system():
    model = ScriptedChatModel(scripted=[AIMessage(content="7 天无理由退货,亲~ [1]")])
    node = make_agent_node(model, _settings())
    state = {"route": "knowledge",
             "evidence": [{"question": "退货政策是什么", "answer": "7 天无理由退货", "score": 0.87}],
             "messages": [HumanMessage("退货政策是什么")]}
    await node(state, _config(Toolkit([], None, None)), [].append)

    sys_msg = model.seen[0][0]
    assert isinstance(sys_msg, SystemMessage)
    assert sys_msg.content.startswith(AGENT_KNOWLEDGE_SYSTEM_PROMPT)   # 知识路 prompt 在前
    assert "7 天无理由" in sys_msg.content      # 证据 answer 进了 system
    assert "退货政策是什么" in sys_msg.content   # 证据 question 进了 system
    assert "0.87" in sys_msg.content            # 证据 score 进了 system
    assert "[1]" in sys_msg.content             # 显式角标从 1 起


async def test_agent_evidence_labels_follow_n_not_position():
    """F2:证据块角标取 e["n"](重排分序 = 前端 sources 事件的角标键),不取列表位置——
    列表是 interleave_first_last 重排产物(位置 i 的 n ≠ i),按位置编号会让前端点 [2]
    弹出另一条证据;非 dict 畸形条目渲染前滤掉,不占号。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="共三条 [1][10][2]")])
    node = make_agent_node(model, _settings())
    evidence = [{"n": 1, "question": "q1", "answer": "a1", "score": 0.9},
                {"n": 10, "question": "q10", "answer": "a10", "score": 0.8},   # interleave 尾→中段
                {"n": 2, "question": "q2", "answer": "a2", "score": 0.7}]
    state = {"route": "knowledge", "evidence": evidence, "messages": [HumanMessage("q")]}
    await node(state, _config(Toolkit([], None, None)), [].append)

    def _labels(content: str) -> list[str]:
        block = content.split("## 本轮检索证据")[1]   # 只数证据块里的行首编号
        return [ln.split("]")[0][1:] for ln in block.splitlines() if ln.startswith("[")]

    labels = _labels(model.seen[0][0].content)
    assert labels == ["1", "10", "2"]                              # 逐位取 n,不是 1/2/3 位置序
    assert set(labels) == {str(e["n"]) for e in evidence}          # 集合恒等于前端角标键集

    # 畸形条目(非 dict)滤掉不占号:[1] 后直接 [2],没有位置序的假 [2]/[3] 漂移
    model2 = ScriptedChatModel(scripted=[AIMessage(content="ok [2]")])
    node2 = make_agent_node(model2, _settings())
    state2 = {"route": "knowledge",
              "evidence": [{"n": 1, "question": "q1", "answer": "a1", "score": 0.9},
                           "junk",                                          # 非 dict:渲染前滤掉
                           {"n": 2, "question": "q2", "answer": "a2", "score": 0.7}],
              "messages": [HumanMessage("q")]}
    await node2(state2, _config(Toolkit([], None, None)), [].append)
    assert _labels(model2.seen[0][0].content) == ["1", "2"]


async def test_agent_business_path_no_evidence_block():
    model = ScriptedChatModel(scripted=[AIMessage(content="查到了~")])
    node = make_agent_node(model, _settings())
    tk = Toolkit([fake_query_order], None, None)
    state = {"route": "business", "evidence": None, "messages": [HumanMessage("订单 1001 到哪了")]}
    await node(state, _config(tk), [].append)

    sys_msg = model.seen[0][0]
    assert isinstance(sys_msg, SystemMessage)
    assert sys_msg.content == AGENT_BUSINESS_SYSTEM_PROMPT   # 业务路原样,不追加证据块
    # 绑定面 = 业务工具 + suggest_actions(不含 query_faq:证据预取架构,agent 不补检索)
    assert [t.name for t in model.binds[-1]] == ["query_order", SUGGEST_ACTIONS_NAME]


async def test_agent_self_check_marker_sinks():
    model = ScriptedChatModel(scripted=[AIMessage(content="【无法回答】这个问题我暂时没有找到依据")])
    node = make_agent_node(model, _settings())
    sink = make_fake_sink()
    state = {"route": "knowledge", "user_message": "代写论文能做吗", "evidence": [],
             "messages": [HumanMessage("代写论文能做吗")]}
    await node(state, _config(Toolkit([], None, sink), cid="88"), [].append)

    assert len(sink.calls) == 1
    raw, source, reason, cid, original = sink.calls[0]
    assert raw == "代写论文能做吗"
    assert source == "self_check"
    assert reason == "【无法回答】这个问题我暂时没有找到依据"   # text[:200],此处未触截断
    assert cid == "88"
    assert original == "代写论文能做吗"

    # 未收敛(带 tool_calls)时不判定:正文即便带 marker 也不落池(只判最终收敛文本)
    model2 = ScriptedChatModel(scripted=[AIMessage(
        content="【无法回答】x",
        tool_calls=[{"name": "query_order", "args": {"order_id": "1"}, "id": "c1"}])])
    node2 = make_agent_node(model2, _settings())
    sink2 = make_fake_sink()
    await node2({"route": "business", "user_message": "q", "messages": [HumanMessage("q")]},
                _config(Toolkit([fake_query_order], None, sink2)), [].append)
    assert sink2.calls == []


async def test_tools_node_suggest_actions_filters_illegal():
    tools_node = make_tools_node(_settings())
    state = {"messages": [AIMessage(content="", tool_calls=[
        {"name": SUGGEST_ACTIONS_NAME, "args": {"options": ["human", "police"]}, "id": "call_9"}])]}
    writer: list[dict] = []
    out = await tools_node(state, _config(Toolkit([], None, None)), writer.append)

    assert out["suggested_actions"] == ["human"]          # police 出了 VALID_ACTIONS,滤掉
    assert writer == [{"type": "actions", "options": ["human"], "reason": "agent"}]
    # 不执行工具,直接合成 ToolMessage 挂回申请单 id
    assert isinstance(out["messages"][0], ToolMessage)
    assert out["messages"][0].tool_call_id == "call_9"


async def test_tools_node_emits_running_done_events():
    tools_node = make_tools_node(_settings())
    tk = Toolkit([fake_query_order], None, None)
    state = {"messages": [AIMessage(content="", tool_calls=[
        {"name": "query_order", "args": {"order_id": "1001"}, "id": "call_1"}])]}
    writer: list[dict] = []
    out = await tools_node(state, _config(tk), writer.append)

    assert writer == [{"type": "tool", "name": "query_order", "status": "running"},
                      {"type": "tool", "name": "query_order", "status": "done", "ok": True}]
    assert isinstance(out["messages"][0], ToolMessage)
    assert "已发货" in out["messages"][0].content


# ── ch06 Task 9:售后路 system prompt / 工具面 / refund 动作事件 ──

_AFTER_SALES_ORDER_1001 = {
    "order_id": "1001", "status": "已签收", "amount": "¥599.00",
    "items": [{"title": "真无线降噪耳机", "qty": 1, "price": "¥599.00"}],
    "created_at": "2026-10-08 10:24", "signed_at": "2026-10-15 14:30",
}


async def test_agent_after_sales_prompt_injects_order_and_evidence():
    """售后路 system:AGENT_AFTER_SALES_SYSTEM_PROMPT 打头 + 订单数据块(单号/状态/商品
    qty×title/金额/下单时间/签收日期/今天日期)+ 证据 [n] 块(角标逻辑与知识路同一套);
    工具面只绑 suggest_actions——订单已由子流程预取,业务工具即便在 Toolkit 里也不进绑定面。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="在 7 天无理由窗口内,可以退 [1]")])
    node = make_agent_node(model, _settings())
    tk = Toolkit([fake_query_order], None, None)
    state = {"route": "after_sales", "order_id": "1001", "order_lookup_ok": True,
             "order_data": _AFTER_SALES_ORDER_1001,
             "evidence": [{"n": 1, "question": "七天无理由适用条件", "answer": "签收后 7 天内",
                           "score": 0.9}],
             "messages": [HumanMessage("订单 1001 的耳机能退吗")]}
    await node(state, _config(tk), [].append)

    sys_msg = model.seen[0][0]
    assert isinstance(sys_msg, SystemMessage)
    assert sys_msg.content.startswith(AGENT_AFTER_SALES_SYSTEM_PROMPT)
    assert "订单号:1001" in sys_msg.content
    assert "状态:已签收" in sys_msg.content
    assert "商品:1×真无线降噪耳机" in sys_msg.content
    assert "金额:¥599.00" in sys_msg.content
    assert "下单时间:2026-10-08 10:24" in sys_msg.content
    assert "签收日期:2026-10-15 14:30" in sys_msg.content
    assert date.today().isoformat() in sys_msg.content       # spec §5.4:今天日期进注入块
    assert "[1] Q: 七天无理由适用条件" in sys_msg.content      # 证据块沿用 [n]=e["n"] 角标
    assert "(score: 0.9)" in sys_msg.content
    # 绑定面恰为单控制工具(业务工具不可达)
    assert [t.name for t in model.binds[-1]] == [SUGGEST_ACTIONS_NAME]


async def test_agent_after_sales_unsigned_and_multi_item_rendering():
    """signed_at None → 「未签收」;多商品按 qty×title 顿号拼接;空证据不铺证据块头。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="运输中的订单暂无法退款")])
    node = make_agent_node(model, _settings())
    state = {"route": "after_sales", "order_id": "1002", "order_lookup_ok": True,
             "order_data": {"order_id": "1002", "status": "运输中", "amount": "¥658.00",
                            "items": [{"title": "104键机械键盘", "qty": 2, "price": "¥329.00"},
                                      {"title": "键盘保护罩", "qty": 1, "price": "¥29.00"}],
                            "created_at": "2026-10-14 19:05", "signed_at": None},
             "evidence": [], "messages": [HumanMessage("订单 1002 能退吗")]}
    await node(state, _config(Toolkit([], None, None)), [].append)

    content = model.seen[0][0].content
    assert "签收日期:未签收" in content
    assert "商品:2×104键机械键盘、1×键盘保护罩" in content
    assert "## 本轮检索证据" not in content


async def test_agent_after_sales_order_not_found_line():
    """查单失败(order_lookup_ok=False)→ system 带「订单查询:未查到该订单」,不残留任何
    订单数据行让模型脑补。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="没有查到这个订单的信息")])
    node = make_agent_node(model, _settings())
    state = {"route": "after_sales", "order_id": "9999", "order_lookup_ok": False,
             "order_data": None, "evidence": [], "messages": [HumanMessage("订单 9999 能退吗")]}
    await node(state, _config(Toolkit([], None, None)), [].append)

    content = model.seen[0][0].content
    assert "未查到" in content
    assert "订单号:" not in content
    assert "签收日期:" not in content
    assert "## 本轮检索证据" not in content


async def test_agent_after_sales_no_empty_order_block_without_lookup():
    """查单没跑过(lookup_ok/order_data 均 None,如纯政策问法直落售后)→ 不铺空订单块头,
    system 原样;空证据同样不铺证据块。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="请问想咨询什么售后问题")])
    node = make_agent_node(model, _settings())
    state = {"route": "after_sales", "order_id": None, "order_lookup_ok": None,
             "order_data": None, "evidence": None, "messages": [HumanMessage("这个能退吗")]}
    await node(state, _config(Toolkit([], None, None)), [].append)

    assert model.seen[0][0].content == AGENT_AFTER_SALES_SYSTEM_PROMPT


async def test_tools_node_refund_action_carries_order_id():
    """spec §6.1:actions 事件 options 含 refund 时附 order_id(当前子流程订单号);
    suggested_actions 合并语义不变(refund 经 VALID_ACTIONS 是合法动作)。
    human/ticket-only 事件形状不变:不附 order_id 键。"""
    tools_node = make_tools_node(_settings())
    state = {"order_id": "1001", "messages": [AIMessage(content="", tool_calls=[
        {"name": SUGGEST_ACTIONS_NAME, "args": {"options": ["refund"]}, "id": "call_r"}])]}
    writer: list[dict] = []
    out = await tools_node(state, _config(Toolkit([], None, None)), writer.append)

    assert writer == [{"type": "actions", "options": ["refund"], "reason": "agent",
                       "order_id": "1001"}]
    assert out["suggested_actions"] == ["refund"]
    assert out["messages"][0].tool_call_id == "call_r"

    state2 = {"order_id": "1001", "messages": [AIMessage(content="", tool_calls=[
        {"name": SUGGEST_ACTIONS_NAME, "args": {"options": ["human"]}, "id": "call_h"}])]}
    writer2: list[dict] = []
    await tools_node(state2, _config(Toolkit([], None, None)), writer2.append)
    assert writer2 == [{"type": "actions", "options": ["human"], "reason": "agent"}]
    assert "order_id" not in writer2[0]


async def test_tools_node_refund_dropped_without_order_id():
    """F3:无 order_id(纯政策路/查单未跑)时 refund 从 legal 与 suggested_actions 剔除,
    绝不发出前端无法提交的空单号退款按钮;human/ticket 照常保留。"""
    tools_node = make_tools_node(_settings())
    state = {"messages": [AIMessage(content="", tool_calls=[
        {"name": SUGGEST_ACTIONS_NAME, "args": {"options": ["human", "refund", "ticket"]},
         "id": "call_r"}])]}          # 无 order_id 键
    writer: list[dict] = []
    out = await tools_node(state, _config(Toolkit([], None, None)), writer.append)

    assert writer == [{"type": "actions", "options": ["human", "ticket"], "reason": "agent"}]
    assert out["suggested_actions"] == ["human", "ticket"]
    assert "order_id" not in writer[0]

    # 空串/None 单号同样不发 refund;且不误伤纯 ticket/human
    state2 = {"order_id": "", "messages": [AIMessage(content="", tool_calls=[
        {"name": SUGGEST_ACTIONS_NAME, "args": {"options": ["refund"]}, "id": "call_e"}])]}
    writer2: list[dict] = []
    out2 = await tools_node(state2, _config(Toolkit([], None, None)), writer2.append)
    assert writer2 == [{"type": "actions", "options": [], "reason": "agent"}]
    assert "order_id" not in writer2[0]
    assert "suggested_actions" not in out2


def test_suggest_actions_face_mentions_refund():
    """Task 2 评审携带项:工具 docstring 与合法动作为空的提示都要列出 refund。"""
    assert "refund" in (suggest_actions.description or "")
    assert "refund" in _SUGGEST_EMPTY_HINT


async def test_agent_self_check_sinks_on_after_sales_refusal():
    """自评闸不设路由闸:售后路最终收敛文本以「【无法回答】」开头同样落池。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="【无法回答】没有查到这个订单,暂时无法判定")])
    node = make_agent_node(model, _settings())
    sink = make_fake_sink()
    state = {"route": "after_sales", "user_message": "这个能退吗", "order_lookup_ok": False,
             "order_data": None, "evidence": [], "messages": [HumanMessage("这个能退吗")]}
    await node(state, _config(Toolkit([], None, sink)), [].append)

    assert len(sink.calls) == 1
    raw, source, reason, cid, original = sink.calls[0]
    assert source == "self_check"
    assert reason.startswith("【无法回答】")
    assert cid == "88"
    assert original == "这个能退吗"
