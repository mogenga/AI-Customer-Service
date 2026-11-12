# tests/test_graph_agent.py
"""ReAct 主力 Agent 单测:agent 节点(D6 三层拼装/纯净 system/背景块 Human/滑窗兜底
trim/model_ctx 留痕/双停止条件/自评闸落池)、tools 节点(suggest_actions 拦截+合法过滤/
真工具 running-done 事件/超长结果 D11 截断)、route_after_agent 两向路由。

ch08 Task 7:写工具确认流——tools 节点遇到 kind="write" 的 spec 先校验(失败走引擎
invalid_args 回执与「校验拦下」审计)、合法则暂存 pending_write_tool_call 并给后续调用
合成 cancelled 回执;ticket_confirm 节点 interrupt 预览卡、resume 确认经引擎
(confirmed=True)执行、取消经引擎拿「权限拒绝」审计后覆写回执文案。

ch07 契约(Task 10):agent 不再读 messages 键——滑窗源 = 组装产物 model_history
(层 2 渲染 + 层 1 原文 + 本轮 Human 殿后);本轮 Human 不单独重建,本轮 ReAct 在途
取 turn_messages[1:](resolve_ctx 追加的首条 Human 剔除);证据/订单数据/梗概从 system
挪进背景块 Human(按需出现,三路全空则无块);滑窗兜底 = langchain trim_messages
(max_tokens = 预算 history 口径,start_on="human")。

钉死的是编排语义,不掺真模型/真外呼:模型用 ScriptedChatModel(scripted 逐条回放,
binds/seen 双观测点——seen 即「实际喂给模型的消息」,拼装顺序断言全靠它),业务工具与
落池通道用 @tool/闭包假件(先例:tests/test_graph_retrieval.py)。多步循环用例手工串
节点并模拟通道合并(messages=add_messages 纯追加、turn_messages=operator.add、其余键
LastValue 覆盖),不进真图——拓扑连线由组装任务(Task 7)负责。
"""
import inspect
import json
import logging
from datetime import date
from typing import Literal

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

import app.graph.nodes.agent as agent_mod
from app.core.config import Settings
from app.core.tokens import count_tokens
from app.graph.nodes.agent import (
    SUGGEST_ACTIONS_NAME,
    _SUGGEST_EMPTY_HINT,
    _SUGGEST_RECORDED,
    make_agent_node,
    make_ticket_confirm_node,
    make_tools_node,
    route_after_agent,
    route_after_tools,
    suggest_actions,
)
from app.graph.prompts import (
    AGENT_AFTER_SALES_SYSTEM_PROMPT,
    AGENT_BUSINESS_SYSTEM_PROMPT,
    AGENT_KNOWLEDGE_SYSTEM_PROMPT,
)
from app.graph.state import Toolkit
from app.services.context_budget import compute_history_budget
from app.tools.catalog import ToolSpec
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


@tool("fat_tool")
async def fake_fat_tool(query: str) -> str:
    """超长结果假件(D11 截断测试用):稀疏英文前缀 + 致密中文主体,count_tokens 远超
    任何合理截断阈值;等比截断的保留段落在稀疏前缀内,token 数远低于阈值(留足
    「…[截断]」后缀余量)。"""
    return "word " * 400 + "订单物流信息" * 900


def make_fake_sink():
    """落池假件:记下每次调用 (raw, source, reason, cid, original_question, retrieved_chunks)。"""
    calls: list[tuple] = []

    async def sink(raw_question, source, reason, conversation_id=None, *,
                   original_question=None, retrieved_chunks=None):
        calls.append((raw_question, source, reason, conversation_id, original_question,
                      retrieved_chunks))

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
    state = {"route": "business", "model_history": [HumanMessage("在吗")],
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
    # 手工串多步镜像真实图通道:messages/checkpoint 累加,model_history = 组装产物
    # (本轮 Human 殿后),turn_messages[0] 是 resolve_ctx 追加的本轮 Human(真实流程)。
    state: dict = {"route": "business",
                   "messages": [HumanMessage("订单 1001 到哪了")],
                   "model_history": [HumanMessage("订单 1001 到哪了")],
                   "turn_messages": [HumanMessage("订单 1001 到哪了")],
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
    # 回灌观测:第二次调用把本轮 ReAct 在途(AI 申请 + 工具回执)喂给了模型,
    # 且排在背景块位次之后(此处无块:[System, Human, AI, Tool])
    assert [type(m).__name__ for m in model.seen[1]] == [
        "SystemMessage", "HumanMessage", "AIMessage", "ToolMessage"]


async def test_agent_sanitizes_orphan_tool_calls_in_prompt_copy():
    """孤儿消毒(R1 Important/R2 更正):model_history 里 AI(tool_calls) 无回执
    (checkpointer 断连残留形态)时,喂模型的副本里合成回执**紧跟孤儿 AI**(就地插入,
    R2 前的补尾会隔出本轮 Human、OpenAI 协议仍 400);只消毒副本,节点返回值零污染。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="订单已发货,请查收~")])
    node = make_agent_node(model, _settings())
    state = {"route": "business",
             "model_history": [HumanMessage("订单 1001 到哪了"),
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
              "model_history": [HumanMessage("订单 1 到哪了"),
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
    state = {"route": "business", "model_history": [HumanMessage("q")], "agent_steps": 1, "agent_tokens": 0}
    out = await node(state, _config(tk), [].append)

    bound = [t.name for t in model.binds[-1]]
    assert bound == [SUGGEST_ACTIONS_NAME]                             # 恰为单工具
    assert not set(bound) & {t.name for t in tk.business_tools}        # 业务工具不可达(收敛不变式)
    assert not out["messages"][0].tool_calls
    assert out["agent_steps"] == 2

    # 第二停止条件(token 预算触顶)同款:同样只留 suggest_actions
    model2 = ScriptedChatModel(scripted=[AIMessage(content="预算已到,如实相告")])
    node2 = make_agent_node(model2, _settings(agent_max_tokens=100))
    state2 = {"route": "business", "model_history": [HumanMessage("q")], "agent_steps": 0, "agent_tokens": 100}
    await node2(state2, _config(tk), [].append)
    assert [t.name for t in model2.binds[-1]] == [SUGGEST_ACTIONS_NAME]


# ── ch07 Task 10:D6 拼装——纯净 system / 背景块 Human / 滑窗兜底 / model_ctx / D11 截断 ──

_PERSONA_BY_ROUTE = {"knowledge": AGENT_KNOWLEDGE_SYSTEM_PROMPT,
                     "business": AGENT_BUSINESS_SYSTEM_PROMPT,
                     "after_sales": AGENT_AFTER_SALES_SYSTEM_PROMPT}


async def test_system_prompt_pure_persona():
    """D6:三路 system 一律纯人设——证据 [n] Q: 行、订单数据块头、早期梗概头一概不再
    拼进 system(每轮字面稳定,前缀缓存不废);注入内容全部挪去背景块 Human。"""
    for route, persona in _PERSONA_BY_ROUTE.items():
        model = ScriptedChatModel(scripted=[AIMessage(content="好的~")])
        node = make_agent_node(model, _settings())
        state = {"route": route,
                 "ctx_summary": "用户早期咨询过发票开具",
                 "evidence": [{"n": 1, "question": "退货条件", "answer": "7 天内可退", "score": 0.9}],
                 "order_lookup_ok": True,
                 "order_data": {"order_id": "1001", "status": "已签收", "amount": "¥599.00",
                                "items": [{"title": "耳机", "qty": 1}], "created_at": "2026-10-08",
                                "signed_at": "2026-10-15"},
                 "model_history": [HumanMessage("q")]}
        await node(state, _config(Toolkit([], None, None)), [].append)

        sys_msg = model.seen[0][0]
        assert isinstance(sys_msg, SystemMessage)
        assert sys_msg.content == persona                     # 逐字等于纯人设,零拼接
        assert "[1] Q:" not in sys_msg.content                # 证据标记不在 system
        assert "## 本轮订单数据" not in sys_msg.content        # 订单块头不在 system
        assert "## 本轮检索证据" not in sys_msg.content
        assert "早期对话梗概" not in sys_msg.content


async def test_context_block_attached_after_user_message():
    """D6 拼装顺序:背景块 = 紧跟本轮 Human 之后的第二条 Human(梗概 + 证据);三路
    注入内容全空的业务路无块——捕获输入恰为 [System, Human(本轮)],无第二条 Human。"""
    # 知识路:ctx_summary + evidence 齐备 → 块殿后,块内含梗概文与 [1] Q:
    model = ScriptedChatModel(scripted=[AIMessage(content="运费 7 天内免费退~ [1]")])
    node = make_agent_node(model, _settings())
    state = {"route": "knowledge",
             "ctx_summary": "用户前几轮咨询过发票开具与订单查询",
             "evidence": [{"n": 1, "question": "运费政策", "answer": "7 天内免费", "score": 0.9}],
             "model_history": [HumanMessage("早期问:发票怎么开"),
                               AIMessage("电子发票可在订单页开具"),
                               HumanMessage("现在问运费谁承担")]}
    await node(state, _config(Toolkit([], None, None)), [].append)

    assert [type(m).__name__ for m in model.seen[0]] == [
        "SystemMessage", "HumanMessage", "AIMessage", "HumanMessage", "HumanMessage"]
    assert model.seen[0][-2].content == "现在问运费谁承担"      # 本轮 Human(model_history 尾)在块前
    block = model.seen[0][-1]
    assert "## 早期对话梗概(背景,供参考)" in block.content
    assert "用户前几轮咨询过发票开具与订单查询" in block.content   # 梗概全文进块
    assert "[1] Q: 运费政策" in block.content                    # 证据 [n] 角标行进块
    assert "## 本轮检索证据" in block.content

    # 业务路:三路注入内容全空 → 无块(裸 system 与本轮 Human,现状同形)
    model2 = ScriptedChatModel(scripted=[AIMessage(content="查到了~")])
    node2 = make_agent_node(model2, _settings())
    state2 = {"route": "business", "model_history": [HumanMessage("订单 1001 到哪了")]}
    await node2(state2, _config(Toolkit([fake_query_order], None, None)), [].append)
    assert [type(m).__name__ for m in model2.seen[0]] == ["SystemMessage", "HumanMessage"]
    assert model2.seen[0][-1].content == "订单 1001 到哪了"       # 无第二条 Human


async def test_react_tail_appended_after_block():
    """D6:本轮 ReAct 在途(turn_messages[1:],剔除首条 resolve_ctx 的本轮 Human)
    排在背景块之后——模型先看齐上下文,再看工具申请与回执。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="查到了,已发货~")])
    node = make_agent_node(model, _settings())
    state = {"route": "business",
             "evidence": [{"n": 1, "question": "发货时效", "answer": "48 小时内", "score": 0.9}],
             "model_history": [HumanMessage("订单 1001 到哪了")],
             "turn_messages": [HumanMessage("订单 1001 到哪了"),
                               AIMessage(content="", tool_calls=[
                                   {"name": "query_order", "args": {"order_id": "1001"}, "id": "c1"}]),
                               ToolMessage(content='{"status": "已发货"}', tool_call_id="c1")]}
    await node(state, _config(Toolkit([fake_query_order], None, None)), [].append)

    # 尾部 = [Human(背景块), AI(tool_calls), Tool]——在途组整体在块后
    assert [type(m).__name__ for m in model.seen[0]] == [
        "SystemMessage", "HumanMessage", "HumanMessage", "AIMessage", "ToolMessage"]
    assert "发货时效" in model.seen[0][2].content                # [2] 是背景块
    assert model.seen[0][3].tool_calls[0]["id"] == "c1"          # 在途 AI 申请
    assert model.seen[0][4].content == '{"status": "已发货"}'     # 在途回执殿后(原样,已应答不补)


async def test_agent_reappends_question_when_history_lacks_it():
    """C2 回归(终审,防御性):组装历史为空 / 尾条不是本轮原话时,agent 在背景块前补一条
    Human(本轮问题)——上游就算给了坏历史,问题也绝不丢;正常形态(尾条恰为本轮)不重复补。"""
    # 形态 1:history 空(上游异常退化 / 装配失手)→ 补本轮回合,问题唯一且在块前
    model = ScriptedChatModel(scripted=[AIMessage(content="已发货~")])
    node = make_agent_node(model, _settings())
    state = {"route": "business", "user_message": "订单 1001 到哪了", "model_history": [],
             "evidence": [{"n": 1, "question": "发货时效", "answer": "48 小时内", "score": 0.9}]}
    await node(state, _config(Toolkit([], None, None)), [].append)
    assert [type(m).__name__ for m in model.seen[0]] == [
        "SystemMessage", "HumanMessage", "HumanMessage"]
    assert model.seen[0][1].content == "订单 1001 到哪了"      # 问题紧跟 system,不丢
    assert "发货时效" in model.seen[0][2].content               # 背景块仍在问题之后

    # 形态 2:history 尾条是别的 AI(历史截断/错位)→ 补问题,不把 AI 当问题
    model2 = ScriptedChatModel(scripted=[AIMessage(content="好的~")])
    node2 = make_agent_node(model2, _settings())
    state2 = {"route": "business", "user_message": "订单 1002 到哪了",
              "model_history": [HumanMessage("订单 1001 到哪了"), AIMessage("已发货")]}
    await node2(state2, _config(Toolkit([], None, None)), [].append)
    assert [type(m).__name__ for m in model2.seen[0]] == [
        "SystemMessage", "HumanMessage", "AIMessage", "HumanMessage"]
    assert model2.seen[0][-1].content == "订单 1002 到哪了"     # 问题殿后

    # 形态 3:history 尾条恰为本轮问题(正常契约)→ 不重复补
    model3 = ScriptedChatModel(scripted=[AIMessage(content="好的~")])
    node3 = make_agent_node(model3, _settings())
    state3 = {"route": "business", "user_message": "订单 1003 到哪了",
              "model_history": [HumanMessage("订单 1003 到哪了")]}
    await node3(state3, _config(Toolkit([], None, None)), [].append)
    assert [type(m).__name__ for m in model3.seen[0]] == ["SystemMessage", "HumanMessage"]
    assert model3.seen[0][-1].content == "订单 1003 到哪了"


async def test_model_ctx_logged(caplog):
    """D10 model_ctx 留痕:调模型前一行 INFO——头部(thread/route/summary_chars/
    window_msgs/window_tokens/total_est)+ summary 全文行 + 实际发出消息逐条 #k 行。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="好的~ [1]")])
    node = make_agent_node(model, _settings())
    state = {"route": "knowledge",
             "ctx_summary": "用户前几轮咨询过发票开具",
             "evidence": [{"n": 1, "question": "运费政策", "answer": "7 天内免费", "score": 0.9}],
             "model_history": [HumanMessage("早期问:发票怎么开"), HumanMessage("现在问运费谁承担")]}
    with caplog.at_level(logging.INFO, logger="app.graph.nodes.agent"):
        await node(state, _config(Toolkit([], None, None)), [].append)

    assert "[ctx:model_ctx]" in caplog.text
    assert "thread=88" in caplog.text and "route=knowledge" in caplog.text
    assert "summary_chars=" in caplog.text and "window_msgs=" in caplog.text
    assert "window_tokens=" in caplog.text and "total_est=" in caplog.text
    assert "summary=用户前几轮咨询过发票开具" in caplog.text        # 梗概全文行(非 - 占位)
    assert "#0 系统:" in caplog.text                              # 逐条行自 System 起
    assert "#1 用户: 早期问:发票怎么开" in caplog.text
    assert "#2 用户: 现在问运费谁承担" in caplog.text
    assert "#3 用户:" in caplog.text                              # 背景块 Human 也在逐条行里
    assert "[node:agent]" in caplog.text                          # 既有节点摘要行保留


async def test_tool_result_truncated():
    """D11:真工具结果落 state 前按 tool_result_max_tokens 截断(ReAct 峰值真封顶);
    suggest_actions 拦截回执绝不截断(哪怕阈值低于回执 token 数,拦截先于截断)。"""
    # 超长真工具:count_tokens(结果) 远超阈值 → 尾部替换「…[截断]」,截后 ≤ 阈值
    tools_node = make_tools_node(_settings(tool_result_max_tokens=100))
    tk = Toolkit([fake_fat_tool], None, None)
    state = {"messages": [AIMessage(content="", tool_calls=[
        {"name": "fat_tool", "args": {"query": "x"}, "id": "call_1"}])]}
    writer: list[dict] = []
    out = await tools_node(state, _config(tk), writer.append)

    content = out["messages"][0].content
    assert content.endswith("…[截断]")
    assert count_tokens(content) <= 100
    assert count_tokens(content) > 0

    # suggest_actions 拦截回执不截断:阈值 5 低于回执 token 数(16),回执仍逐字原样
    tools_node_tiny = make_tools_node(_settings(tool_result_max_tokens=5))
    state2 = {"messages": [AIMessage(content="", tool_calls=[
        {"name": SUGGEST_ACTIONS_NAME, "args": {"options": ["human"]}, "id": "call_2"}])]}
    out2 = await tools_node_tiny(state2, _config(Toolkit([], None, None)), [].append)
    assert out2["messages"][0].content == _SUGGEST_RECORDED


async def test_trim_messages_floor():
    """D8 滑窗兜底:组装产物出现超预算巨轮(锚点降级的异常兜底)时,trim_messages
    (strategy=last, start_on=human, max_tokens=预算 history 口径)把最老巨轮整轮裁掉,
    保留窗从 HumanMessage 起步、首条绝不落在 ToolMessage 上。"""
    settings = _settings(model_context_window=2000, max_output_tokens=100,
                         max_user_input_tokens=100, agent_max_steps=0,
                         system_reserve_tokens=0, rerank_top_k=1,  # ge=1:预留额度靠 item=0 归零
                         evidence_item_reserve_tokens=0, summary_reserve_tokens=0,
                         safety_margin_tokens=0)            # 滑窗 = 1800
    assert compute_history_budget(settings).history == 1800

    model = ScriptedChatModel(scripted=[AIMessage(content="好的~")])
    node = make_agent_node(model, settings)
    giant_human = "第一轮问题:" + "长" * 2000                 # ≈2006 token,单轮即超滑窗
    giant_ai = "第一轮回答:" + "长" * 2000
    state = {"route": "business",
             "model_history": [HumanMessage(giant_human), AIMessage(giant_ai),
                               HumanMessage("第二轮:订单 1002 到哪了"),
                               AIMessage("第二轮回答:订单 1002 已经签收,请查收~")]}
    await node(state, _config(Toolkit([], None, None)), [].append)

    seen = model.seen[0]
    assert [type(m).__name__ for m in seen] == ["SystemMessage", "HumanMessage", "AIMessage"]
    assert isinstance(seen[1], HumanMessage)                   # 保留窗从 Human 起步
    assert not isinstance(seen[1], ToolMessage)                # 首条绝不落在工具回执上
    assert seen[1].content == "第二轮:订单 1002 到哪了"          # 最新轮整轮保住
    assert "第一轮" not in "".join(m.text for m in seen)        # 巨轮整体被裁,无半个残留


# ── 证据块/订单块渲染(挂载点 = 背景块 Human,渲染逻辑 ch06 原样复用)──────────

_AFTER_SALES_ORDER_1001 = {
    "order_id": "1001", "status": "已签收", "amount": "¥599.00",
    "items": [{"title": "真无线降噪耳机", "qty": 1, "price": "¥599.00"}],
    "created_at": "2026-10-08 10:24", "signed_at": "2026-10-15 14:30",
}


async def test_agent_knowledge_block_renders_evidence():
    """知识路:证据进背景块 Human(渲染与 ch06 同一套 [n] 角标逻辑),system 纯人设。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="7 天无理由退货,亲~ [1]")])
    node = make_agent_node(model, _settings())
    state = {"route": "knowledge",
             "evidence": [{"question": "退货政策是什么", "answer": "7 天无理由退货", "score": 0.87}],
             "model_history": [HumanMessage("退货政策是什么")]}
    await node(state, _config(Toolkit([], None, None)), [].append)

    assert [type(m).__name__ for m in model.seen[0]] == [
        "SystemMessage", "HumanMessage", "HumanMessage"]
    assert model.seen[0][0].content == AGENT_KNOWLEDGE_SYSTEM_PROMPT    # 纯人设,零拼接
    block = model.seen[0][2]
    assert "7 天无理由退货" in block.content      # 证据 answer 进了块
    assert "退货政策是什么" in block.content      # 证据 question 进了块
    assert "0.87" in block.content               # 证据 score 进了块
    assert "[1]" in block.content                # 显式角标从 1 起


async def test_agent_evidence_labels_follow_n_not_position():
    """F2:证据块角标取 e["n"](重排分序 = 前端 sources 事件的角标键),不取列表位置——
    列表是 interleave_first_last 重排产物(位置 i 的 n ≠ i),按位置编号会让前端点 [2]
    弹出另一条证据;非 dict 畸形条目渲染前滤掉,不占号。挂载点 = 背景块 Human。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="共三条 [1][10][2]")])
    node = make_agent_node(model, _settings())
    evidence = [{"n": 1, "question": "q1", "answer": "a1", "score": 0.9},
                {"n": 10, "question": "q10", "answer": "a10", "score": 0.8},   # interleave 尾→中段
                {"n": 2, "question": "q2", "answer": "a2", "score": 0.7}]
    state = {"route": "knowledge", "evidence": evidence,
             "model_history": [HumanMessage("q")]}
    await node(state, _config(Toolkit([], None, None)), [].append)

    def _labels(content: str) -> list[str]:
        block = content.split("## 本轮检索证据")[1]   # 只数证据块里的行首编号
        return [ln.split("]")[0][1:] for ln in block.splitlines() if ln.startswith("[")]

    block = model.seen[0][2].content
    labels = _labels(block)
    assert labels == ["1", "10", "2"]                              # 逐位取 n,不是 1/2/3 位置序
    assert set(labels) == {str(e["n"]) for e in evidence}          # 集合恒等于前端角标键集

    # 畸形条目(非 dict)滤掉不占号:[1] 后直接 [2],没有位置序的假 [2]/[3] 漂移
    model2 = ScriptedChatModel(scripted=[AIMessage(content="ok [2]")])
    node2 = make_agent_node(model2, _settings())
    state2 = {"route": "knowledge",
              "evidence": [{"n": 1, "question": "q1", "answer": "a1", "score": 0.9},
                           "junk",                                          # 非 dict:渲染前滤掉
                           {"n": 2, "question": "q2", "answer": "a2", "score": 0.7}],
              "model_history": [HumanMessage("q")]}
    await node2(state2, _config(Toolkit([], None, None)), [].append)
    assert _labels(model2.seen[0][2].content) == ["1", "2"]


async def test_agent_business_path_no_evidence_block():
    model = ScriptedChatModel(scripted=[AIMessage(content="查到了~")])
    node = make_agent_node(model, _settings())
    tk = Toolkit([fake_query_order], None, None)
    state = {"route": "business", "evidence": None, "model_history": [HumanMessage("订单 1001 到哪了")]}
    await node(state, _config(tk), [].append)

    sys_msg = model.seen[0][0]
    assert isinstance(sys_msg, SystemMessage)
    assert sys_msg.content == AGENT_BUSINESS_SYSTEM_PROMPT   # 业务路纯人设原样
    assert [type(m).__name__ for m in model.seen[0]] == ["SystemMessage", "HumanMessage"]
    # 绑定面 = 业务工具 + suggest_actions(不含 query_faq:证据预取架构,agent 不补检索)
    assert [t.name for t in model.binds[-1]] == ["query_order", SUGGEST_ACTIONS_NAME]


async def test_agent_self_check_marker_sinks():
    model = ScriptedChatModel(scripted=[AIMessage(content="【无法回答】这个问题我暂时没有找到依据")])
    node = make_agent_node(model, _settings())
    sink = make_fake_sink()
    state = {"route": "knowledge", "user_message": "代写论文能做吗", "evidence": [],
             "model_history": [HumanMessage("代写论文能做吗")]}
    await node(state, _config(Toolkit([], None, sink), cid="88"), [].append)

    assert len(sink.calls) == 1
    raw, source, reason, cid, original, chunks = sink.calls[0]
    assert raw == "代写论文能做吗"
    assert source == "self_check"
    assert reason == "【无法回答】这个问题我暂时没有找到依据"   # text[:200],此处未触截断
    assert cid == "88"
    assert original == "代写论文能做吗"
    assert chunks is None          # 证据为空:快照 None(那一轮没留下证据)

    # 未收敛(带 tool_calls)时不判定:正文即便带 marker 也不落池(只判最终收敛文本)
    model2 = ScriptedChatModel(scripted=[AIMessage(
        content="【无法回答】x",
        tool_calls=[{"name": "query_order", "args": {"order_id": "1"}, "id": "c1"}])])
    node2 = make_agent_node(model2, _settings())
    sink2 = make_fake_sink()
    await node2({"route": "business", "user_message": "q",
                 "model_history": [HumanMessage("q")]},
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


async def test_agent_after_sales_prompt_injects_order_and_evidence():
    """售后路:system = 纯售后人设;订单数据块(单号/状态/商品 qty×title/金额/下单时间/
    签收日期/今天日期)+ 证据 [n] 块(角标逻辑与知识路同一套)全部进背景块 Human。
    ch08 D16 修订:售后路同样绑全清单 + suggest_actions(只读工具可达),仅超限收敛。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="在 7 天无理由窗口内,可以退 [1]")])
    node = make_agent_node(model, _settings())
    tk = Toolkit([fake_query_order], None, None)
    state = {"route": "after_sales", "order_id": "1001", "order_lookup_ok": True,
             "order_data": _AFTER_SALES_ORDER_1001,
             "evidence": [{"n": 1, "question": "七天无理由适用条件", "answer": "签收后 7 天内",
                           "score": 0.9}],
             "model_history": [HumanMessage("订单 1001 的耳机能退吗")]}
    await node(state, _config(tk), [].append)

    assert [type(m).__name__ for m in model.seen[0]] == [
        "SystemMessage", "HumanMessage", "HumanMessage"]
    sys_msg = model.seen[0][0]
    assert isinstance(sys_msg, SystemMessage)
    assert sys_msg.content == AGENT_AFTER_SALES_SYSTEM_PROMPT     # 纯人设,零拼接
    block = model.seen[0][2]
    assert "订单号:1001" in block.content
    assert "状态:已签收" in block.content
    assert "商品:1×真无线降噪耳机" in block.content
    assert "金额:¥599.00" in block.content
    assert "下单时间:2026-10-08 10:24" in block.content
    assert "签收日期:2026-10-15 14:30" in block.content
    assert date.today().isoformat() in block.content              # spec §5.4:今天日期进注入块
    assert "[1] Q: 七天无理由适用条件" in block.content            # 证据块沿用 [n]=e["n"] 角标
    assert "(score: 0.9)" in block.content
    # ch08 D16:售后路绑全清单 + 控制工具(订单/政策证据虽已预取,只读工具仍可达)
    assert [t.name for t in model.binds[-1]] == ["query_order", SUGGEST_ACTIONS_NAME]


async def test_agent_after_sales_unsigned_and_multi_item_rendering():
    """signed_at None → 「未签收」;多商品按 qty×title 顿号拼接;空证据不铺证据块头。
    注入点 = 背景块 Human。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="运输中的订单暂无法退款")])
    node = make_agent_node(model, _settings())
    state = {"route": "after_sales", "order_id": "1002", "order_lookup_ok": True,
             "order_data": {"order_id": "1002", "status": "运输中", "amount": "¥658.00",
                            "items": [{"title": "104键机械键盘", "qty": 2, "price": "¥329.00"},
                                      {"title": "键盘保护罩", "qty": 1, "price": "¥29.00"}],
                            "created_at": "2026-10-14 19:05", "signed_at": None},
             "evidence": [], "model_history": [HumanMessage("订单 1002 能退吗")]}
    await node(state, _config(Toolkit([], None, None)), [].append)

    block = model.seen[0][2].content
    assert "签收日期:未签收" in block
    assert "商品:2×104键机械键盘、1×键盘保护罩" in block
    assert "## 本轮检索证据" not in block


async def test_agent_after_sales_order_not_found_line():
    """查单失败(order_lookup_ok=False)→ 背景块带「订单查询:未查到该订单」,不残留任何
    订单数据行让模型脑补。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="没有查到这个订单的信息")])
    node = make_agent_node(model, _settings())
    state = {"route": "after_sales", "order_id": "9999", "order_lookup_ok": False,
             "order_data": None, "evidence": [],
             "model_history": [HumanMessage("订单 9999 能退吗")]}
    await node(state, _config(Toolkit([], None, None)), [].append)

    block = model.seen[0][2].content
    assert "未查到" in block
    assert "订单号:" not in block
    assert "签收日期:" not in block
    assert "## 本轮检索证据" not in block


async def test_agent_after_sales_no_empty_order_block_without_lookup():
    """查单没跑过(lookup_ok/order_data 均 None,如纯政策问法直落售后)且证据空 → 背景块
    整体不出现(无第二条 Human),system 原样纯人设。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="请问想咨询什么售后问题")])
    node = make_agent_node(model, _settings())
    state = {"route": "after_sales", "order_id": None, "order_lookup_ok": None,
             "order_data": None, "evidence": None,
             "model_history": [HumanMessage("这个能退吗")]}
    await node(state, _config(Toolkit([], None, None)), [].append)

    assert [type(m).__name__ for m in model.seen[0]] == ["SystemMessage", "HumanMessage"]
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
             "order_data": None, "evidence": [],
             "model_history": [HumanMessage("这个能退吗")]}
    await node(state, _config(Toolkit([], None, sink)), [].append)

    assert len(sink.calls) == 1
    raw, source, reason, cid, original, chunks = sink.calls[0]
    assert source == "self_check"
    assert reason.startswith("【无法回答】")
    assert cid == "88"
    assert original == "这个能退吗"


async def test_self_check_pools_with_state_evidence_snapshot():
    """证据进背景块的那轮自检拒答:快照 = state["evidence"] 前 5(按 n 升序、六字段);
    审核页靠它判断模型为何答不上——有证据却拒答与真没证据是两种问题。"""
    model = ScriptedChatModel(scripted=[AIMessage(content="【无法回答】现有资料不足以判断")])
    node = make_agent_node(model, _settings())
    sink = make_fake_sink()
    evidence = [
        # 交错序:位置 ≠ 排名;第 6 条(n=6)超出 Top5 快照
        {"n": 1, "chunk_id": 11, "section_path": "退货/条件", "question": "q1",
         "answer": "a1", "category": "商品FAQ", "score": 0.42},
        {"n": 3, "chunk_id": 13, "section_path": "退货/例外", "question": "q3",
         "answer": "a3", "category": "商品FAQ", "score": 0.31},
        {"n": 2, "chunk_id": 12, "section_path": "退货/运费", "question": "q2",
         "answer": "a2", "category": "商品FAQ", "score": 0.38},
        {"n": 4, "chunk_id": 14, "question": "q4", "answer": "a4", "score": 0.2},
        {"n": 5, "chunk_id": 15, "question": "q5", "answer": "a5", "score": 0.1},
        {"n": 6, "chunk_id": 16, "question": "q6", "answer": "a6", "score": 0.05},
    ]
    state = {"route": "knowledge", "user_message": "这个能退吗", "evidence": evidence,
             "model_history": [HumanMessage("这个能退吗")]}
    await node(state, _config(Toolkit([], None, sink), cid="88"), [].append)

    assert len(sink.calls) == 1
    *_, chunks = sink.calls[0]
    assert chunks == [
        {"n": 1, "chunk_id": 11, "section_path": "退货/条件", "question": "q1",
         "answer": "a1", "score": 0.42},
        {"n": 2, "chunk_id": 12, "section_path": "退货/运费", "question": "q2",
         "answer": "a2", "score": 0.38},
        {"n": 3, "chunk_id": 13, "section_path": "退货/例外", "question": "q3",
         "answer": "a3", "score": 0.31},
        {"n": 4, "chunk_id": 14, "section_path": None, "question": "q4",
         "answer": "a4", "score": 0.2},
        {"n": 5, "chunk_id": 15, "section_path": None, "question": "q5",
         "answer": "a5", "score": 0.1},
    ]


# ── ch08 Task 7:写工具确认流(tools 节点暂存 / ticket_confirm 节点)──────────────

@tool("create_ticket")
async def fake_create_ticket(description: str,
                             ticket_type: Literal["售后", "投诉", "咨询"]) -> str:
    """创建人工工单(单测假件;kind=write 由 ToolSpec 标)。"""
    return json.dumps({"ticket_no": "TK-1001", "status": "待处理"}, ensure_ascii=False)


@tool("create_ticket_fat")
async def fake_fat_create_ticket(description: str,
                                 ticket_type: Literal["售后", "投诉", "咨询"]) -> str:
    """超长出参的写工具假件(D11 截断测试用;稀疏英文前缀 + 致密中文主体,同 fat_tool)。"""
    return "word " * 400 + "工单受理记录" * 900


def _write_specs() -> dict[str, ToolSpec]:
    """只读/写两类 spec 的元数据面(business_tools 与之同源同序)。"""
    return {s.name: s for s in (ToolSpec.make(fake_query_order),
                                ToolSpec.make(fake_create_ticket, kind="write"))}


def make_audit_probe():
    """审计回调假件(签名 = ToolAuditRepo.log 的关键字参数):记下每次调用。"""
    calls: list[dict] = []

    async def audit(**kwargs):
        calls.append(kwargs)

    audit.calls = calls
    return audit


def _patch_interrupt(monkeypatch, resume):
    """ticket_confirm 的 interrupt 注入口(先例:after_sales 的 _interrupt 间接引用)。"""
    calls: list = []

    def fake_interrupt(value):
        calls.append(value)
        return resume

    monkeypatch.setattr(agent_mod, "_interrupt", fake_interrupt)
    return calls


_PENDING_TICKET = {"name": "create_ticket",
                   "args": {"description": "耳机坏了,要换新", "ticket_type": "售后"},
                   "id": "call_2"}


async def test_tools_defers_write_and_synthesizes_cancelled_receipts():
    """Review Focus 2:写工具被暂存,其后的调用合成 cancelled 回执,不进状态丢孤儿。"""
    tools_node = make_tools_node(_settings())
    tk = Toolkit([fake_query_order, fake_create_ticket, fake_query_order],
                 tool_specs=_write_specs())
    state = {"messages": [AIMessage(content="", tool_calls=[
        {"name": "query_order", "args": {"order_id": "1001"}, "id": "call_1"},
        {"name": "create_ticket", "args": {"description": "耳机坏了,要换新",
                                           "ticket_type": "售后"}, "id": "call_2"},
        {"name": "query_order", "args": {"order_id": "1002"}, "id": "call_3"}])]}
    writer: list[dict] = []
    out = await tools_node(state, _config(tk), writer.append)

    assert out["pending_write_tool_call"]["name"] == "create_ticket"
    assert out["pending_write_tool_call"]["id"] == "call_2"
    ids = {m.tool_call_id: m for m in out["messages"]}
    assert "已转建单确认" in ids["call_3"].content      # 后续调用被合成回执
    assert json.loads(ids["call_3"].content)["error"] == "cancelled"
    assert "call_2" not in ids                          # 写工具本身不出回执,等确认节点
    assert "1001" in ids["call_1"].content              # 之前的只读调用照常执行
    # 状态帧只覆盖真执行的那一个只读调用;写工具与后续调用零帧(未发生调用)
    assert writer == [{"type": "tool", "name": "query_order", "status": "running"},
                      {"type": "tool", "name": "query_order", "status": "done", "ok": True}]


async def test_tools_write_defer_then_no_remaining_calls():
    """写工具是最后一个调用 → 只暂存,无合成回执;pending 落 state,后续路由去确认节点。"""
    tools_node = make_tools_node(_settings())
    tk = Toolkit([fake_create_ticket], tool_specs=_write_specs())
    state = {"messages": [AIMessage(content="", tool_calls=[dict(_PENDING_TICKET)])]}
    writer: list[dict] = []
    out = await tools_node(state, _config(tk), writer.append)

    assert out["pending_write_tool_call"] == _PENDING_TICKET
    assert out["messages"] == [] and out["turn_messages"] == []   # 本次零回执
    assert writer == []
    assert route_after_tools(out) == "ticket_confirm"
    assert route_after_tools({"pending_write_tool_call": None}) == "agent"


async def test_tools_invalid_write_args_rejected_without_preview():
    """写工具参数不合法 → 回 invalid_args,不暂存(不弹卡片)。"""
    tools_node = make_tools_node(_settings())
    tk = Toolkit([fake_create_ticket], tool_specs=_write_specs())
    state = {"messages": [AIMessage(content="", tool_calls=[
        {"name": "create_ticket", "args": {"description": "耳机坏了", "ticket_type": "退款"},
         "id": "call_2"}])]}
    writer: list[dict] = []
    out = await tools_node(state, _config(tk), writer.append)

    assert out["pending_write_tool_call"] is None       # 不暂存,不弹卡片
    (tmsg,) = out["messages"]
    payload = json.loads(tmsg.content)
    assert payload["error"] == "invalid_args"
    assert "ticket_type" in payload["detail"]           # 中文逐字段说明(引擎同一口径)
    assert tmsg.tool_call_id == "call_2"
    assert writer == []                                 # 工具零调用,不发状态帧
    assert route_after_tools(out) == "agent"            # 回 agent,不进确认节点


async def test_tools_invalid_write_args_audited_as_validation_blocked():
    """校验失败走引擎路径:审计一条「校验拦下」,工具本体零调用。"""
    audit = make_audit_probe()
    tools_node = make_tools_node(_settings(), audit=audit)
    tk = Toolkit([fake_create_ticket], tool_specs=_write_specs())
    state = {"messages": [AIMessage(content="", tool_calls=[
        {"name": "create_ticket", "args": {"description": "耳机坏了", "ticket_type": "退款"},
         "id": "call_2"}])]}
    await tools_node(state, _config(tk, cid="7"), [].append)

    (row,) = audit.calls
    assert row["status"] == "校验拦下"
    assert row["tool_name"] == "create_ticket" and row["tool_source"] == "builtin"
    assert row["conversation_id"] == "7" and row["tool_call_id"] == "call_2"


async def test_tools_audit_kwargs_forwarded_for_model_calls():
    """审计接线:模型发起的只读调用经引擎落一条「成功」,kwargs 与 ToolAuditRepo.log
    逐字对齐(conversation_id 取 thread_id;来源/参数/结果摘要齐全)。"""
    audit = make_audit_probe()
    tools_node = make_tools_node(_settings(), audit=audit)
    tk = Toolkit([fake_query_order], tool_specs=_write_specs())
    state = {"messages": [AIMessage(content="", tool_calls=[
        {"name": "query_order", "args": {"order_id": "1001"}, "id": "call_1"}])]}
    await tools_node(state, _config(tk, cid="7"), [].append)

    (row,) = audit.calls
    assert set(row) == {"conversation_id", "tool_call_id", "tool_name", "tool_source",
                        "mcp_server", "arguments", "result_summary", "status",
                        "error_message", "retry_count", "duration_ms"}
    assert row["conversation_id"] == "7" and row["tool_call_id"] == "call_1"
    assert row["tool_source"] == "builtin" and row["mcp_server"] is None
    assert row["arguments"] == {"order_id": "1001"}
    assert row["status"] == "成功" and row["retry_count"] == 0
    assert "已发货" in row["result_summary"] and row["error_message"] is None


async def test_tools_mcp_timeout_override_face(monkeypatch):
    """超时覆盖表:MCP 工具用 mcp_call_timeout_seconds,内置回落 tool_timeout_seconds
    (query_faq 类长工具不在本节点工具面,不加覆盖)。"""
    seen: list[dict] = []
    real_registry = agent_mod.ToolRegistry

    class _SpyRegistry(real_registry):
        def __init__(self, tools, *args, **kwargs):
            seen.append({"timeouts": kwargs.get("timeouts"), "specs": kwargs.get("specs"),
                         "audit": kwargs.get("audit")})
            super().__init__(tools, *args, **kwargs)

    monkeypatch.setattr(agent_mod, "ToolRegistry", _SpyRegistry)
    mcp_specs = {**_write_specs(),
                 "query_logistics": ToolSpec(
                     name="query_logistics", description="查询物流", parameters={"type": "object"},
                     kind="read", source="mcp", mcp_server="logistics",
                     tool=fake_query_order)}
    settings = _settings(mcp_call_timeout_seconds=12.5)
    tools_node = make_tools_node(settings, audit="AUDIT")
    tk = Toolkit([fake_create_ticket], tool_specs=mcp_specs)
    state = {"messages": [AIMessage(content="", tool_calls=[dict(_PENDING_TICKET)])]}
    await tools_node(state, _config(tk), [].append)

    (call,) = seen
    assert call["timeouts"] == {"query_logistics": 12.5}   # 内置工具无覆盖(回落通用超时)
    assert call["specs"] is tk.tool_specs                   # 元数据面原样透传
    assert call["audit"] == "AUDIT"


async def test_ticket_confirm_executes_on_confirmed(monkeypatch):
    """resume {"confirmed": True} → 引擎 confirmed=True → ToolMessage 回灌,清空 pending。"""
    calls = _patch_interrupt(monkeypatch, {"confirmed": True})
    audit = make_audit_probe()
    node = make_ticket_confirm_node(_settings(), audit=audit)
    tk = Toolkit([fake_create_ticket], tool_specs=_write_specs())
    out = await node({"pending_write_tool_call": dict(_PENDING_TICKET)}, _config(tk, cid="7"))

    assert calls == [{"type": "ticket_preview", "ticket_type": "售后",
                      "description": "耳机坏了,要换新"}]
    (tmsg,) = out["messages"]
    assert tmsg.tool_call_id == "call_2"
    assert "TK-1001" in tmsg.content                    # 引擎真执行了写工具
    assert out["turn_messages"] == out["messages"]
    assert out["pending_write_tool_call"] is None
    (row,) = audit.calls
    assert row["status"] == "成功" and row["tool_name"] == "create_ticket"


async def test_ticket_confirm_rejects_on_cancel(monkeypatch):
    """resume {"confirmed": False} / 垃圾 → ToolMessage 取消话术 + 审计「权限拒绝」。"""
    for resume in ({"confirmed": False}, {"confirmed": "true"}, {}, None, "junk"):
        _patch_interrupt(monkeypatch, resume)
        audit = make_audit_probe()
        node = make_ticket_confirm_node(_settings(), audit=audit)
        tk = Toolkit([fake_create_ticket], tool_specs=_write_specs())
        out = await node({"pending_write_tool_call": dict(_PENDING_TICKET)}, _config(tk))

        (tmsg,) = out["messages"]
        assert tmsg.tool_call_id == "call_2"
        assert tmsg.content == "用户取消了本次建单,未创建工单"
        assert out["pending_write_tool_call"] is None
        assert out["turn_messages"] == out["messages"]
        (row,) = audit.calls                           # 单一审计路径:引擎写的那一条
        assert row["status"] == "权限拒绝"
        assert row["tool_name"] == "create_ticket"


async def test_ticket_confirm_truncates_confirmed_result_only(monkeypatch):
    """D11 同一口径:确认路径的真写工具结果同样入 state 前截断;取消路径是合成短文本,
    不经截断(阈值压到 5 token,回执仍逐字原样)。"""
    _patch_interrupt(monkeypatch, {"confirmed": True})
    node = make_ticket_confirm_node(_settings(tool_result_max_tokens=100))
    fat_specs = {"create_ticket_fat": ToolSpec.make(fake_fat_create_ticket, kind="write")}
    tk_fat = Toolkit([fake_fat_create_ticket], tool_specs=fat_specs)
    pending_fat = {"name": "create_ticket_fat", "args": dict(_PENDING_TICKET["args"]),
                   "id": "call_fat"}
    out = await node({"pending_write_tool_call": pending_fat}, _config(tk_fat))
    (tmsg,) = out["messages"]
    assert tmsg.content.endswith("…[截断]")
    assert count_tokens(tmsg.content) <= 100

    # 取消路径不截断:阈值 5 低于取消话术 token 数,回执仍逐字原样
    _patch_interrupt(monkeypatch, {"confirmed": False})
    node2 = make_ticket_confirm_node(_settings(tool_result_max_tokens=5))
    tk = Toolkit([fake_create_ticket], tool_specs=_write_specs())
    out2 = await node2({"pending_write_tool_call": dict(_PENDING_TICKET)}, _config(tk))
    assert out2["messages"][0].content == "用户取消了本次建单,未创建工单"


async def test_ticket_confirm_no_writer_before_interrupt(monkeypatch):
    """interrupt 前零 writer(复用 ch06 订单卡片的探针写法):签名无 writer,返回值只含
    state 键,且事件面一张帧都不发。"""
    node = make_ticket_confirm_node(_settings())
    assert list(inspect.signature(node).parameters) == ["state", "config"]

    seen: list = []

    def boom_registry(*args, **kwargs):     # 无 pending 时压根不该建引擎
        seen.append((args, kwargs))
        raise AssertionError("pending 为空时不应构造 ToolRegistry")

    monkeypatch.setattr(agent_mod, "ToolRegistry", boom_registry)
    out = await node({"pending_write_tool_call": None}, _config(Toolkit([], None, None)))
    assert out == {"pending_write_tool_call": None}
    assert seen == []


@pytest.mark.parametrize("raw_id, expected", [
    ("call_2", "call_2"), (7, "7"), (7.5, "7.5"), (None, ""), ({"a": 1}, ""), (["x"], ""),
])
async def test_ticket_confirm_normalizes_non_scalar_id(monkeypatch, raw_id, expected):
    """same-shape id 加固(Task 5 复审):非标量 id 不得让 ToolMessage 构造抛穿——
    str 原样、int/float 强转、其余兜空串。"""
    _patch_interrupt(monkeypatch, {"confirmed": True})
    node = make_ticket_confirm_node(_settings())
    tk = Toolkit([fake_create_ticket], tool_specs=_write_specs())
    pending = {"name": "create_ticket", "args": dict(_PENDING_TICKET["args"]), "id": raw_id}
    out = await node({"pending_write_tool_call": pending}, _config(tk))
    (tmsg,) = out["messages"]
    assert tmsg.tool_call_id == expected


async def test_tools_non_string_name_does_not_crash():
    """name 非字符串(dict/list 不可哈希)时 spec 查找不抛:按无 spec 当只读交引擎,
    由引擎的 unknown_tool 兜底回执(永不抛出契约)。"""
    tools_node = make_tools_node(_settings())
    tk = Toolkit([fake_query_order], tool_specs=_write_specs())
    msg = AIMessage.model_construct(content="", tool_calls=[
        {"name": {"x": 1}, "args": {}, "id": "call_n"}])
    out = await tools_node({"messages": [msg]}, _config(tk), [].append)

    (tmsg,) = out["messages"]
    assert json.loads(tmsg.content)["error"] == "unknown_tool"
    assert out["pending_write_tool_call"] is None


@pytest.mark.parametrize("raw_id, expected", [
    ("call_9", "call_9"), (9, "9"), (9.5, "9.5"), (None, ""), ({"a": 1}, ""),
])
async def test_tools_synthetic_receipts_normalize_id(raw_id, expected):
    """synthetic ToolMessage 的 id 归一:写工具后的 cancelled 回执与 suggest_actions
    回执都按 str/int/float → str、其余 → "" 的同一口径归一(非标量构造不抛)。"""
    tools_node = make_tools_node(_settings())
    tk = Toolkit([fake_create_ticket], tool_specs=_write_specs())

    # cancelled 回执(写工具之后排着的调用)
    write = {"name": "create_ticket", "args": dict(_PENDING_TICKET["args"]), "id": "call_1"}
    trailing = {"name": "query_order", "args": {"order_id": "1001"}, "id": raw_id}
    msg = AIMessage.model_construct(content="", tool_calls=[write, trailing])
    out = await tools_node({"messages": [msg]}, _config(tk), [].append)
    (tmsg,) = out["messages"]
    assert tmsg.tool_call_id == expected

    # suggest_actions 拦截回执
    suggest = {"name": SUGGEST_ACTIONS_NAME, "args": {"options": ["human"]}, "id": raw_id}
    msg2 = AIMessage.model_construct(content="", tool_calls=[suggest])
    out2 = await tools_node({"messages": [msg2]}, _config(Toolkit([], None, None)), [].append)
    assert out2["messages"][0].tool_call_id == expected


# ── ch09 T11:trace 数据面透传——节点把 LangGraph 注入的 config 交给引擎/工具 ──────────


class _ConfigRecorder:
    """假工具:记录 ainvoke 收到的 kwargs(LangChain 回调据此把工具调用记成 span)。"""

    def __init__(self, name: str, result: str) -> None:
        self.name = name
        self.result = result
        self.calls: list[dict] = []

    async def ainvoke(self, args: dict, **kwargs):
        self.calls.append({"args": args, **kwargs})
        return self.result


async def test_tools_node_forwards_config_to_registry():
    """只读工具路径:execute 收到 trace_config=节点 config(configurable.thread_id 可读)。"""
    recorder = _ConfigRecorder("query_order", json.dumps({"order_id": "1001"}))
    tools_node = make_tools_node(_settings())
    tk = Toolkit([recorder], tool_specs={"query_order": ToolSpec.make(fake_query_order)})
    state = {"messages": [AIMessage(content="", tool_calls=[
        {"name": "query_order", "args": {"order_id": "1001"}, "id": "call_1"}])]}
    out = await tools_node(state, _config(tk, cid="88"), [].append)

    assert out["messages"][0].tool_call_id == "call_1"
    (call,) = recorder.calls
    assert call["config"]["configurable"]["thread_id"] == "88"


async def test_tools_invalid_write_preexecute_forwards_config(monkeypatch):
    """写工具参数不合法走引擎 invalid_args 的那次 execute 同样带 trace_config。"""
    seen: list = []
    real_registry = agent_mod.ToolRegistry

    class _SpyRegistry(real_registry):
        async def execute(self, tool_call, **kwargs):
            seen.append(kwargs.get("trace_config"))
            return await super().execute(tool_call, **kwargs)

    monkeypatch.setattr(agent_mod, "ToolRegistry", _SpyRegistry)
    tools_node = make_tools_node(_settings())
    tk = Toolkit([fake_create_ticket], tool_specs=_write_specs())
    state = {"messages": [AIMessage(content="", tool_calls=[
        {"name": "create_ticket", "args": {"description": "x", "ticket_type": "不合法"},
         "id": "call_bad"}])]}
    out = await tools_node(state, _config(tk, cid="88"), [].append)

    assert json.loads(out["messages"][0].content)["error"] == "invalid_args"
    (trace_config,) = seen
    assert trace_config["configurable"]["thread_id"] == "88"


async def test_ticket_confirm_forwards_config_to_registry(monkeypatch):
    """ticket_confirm 的确认路径 execute 同样带 trace_config。"""
    _patch_interrupt(monkeypatch, {"confirmed": True})
    seen: list = []
    real_registry = agent_mod.ToolRegistry

    class _SpyRegistry(real_registry):
        async def execute(self, tool_call, **kwargs):
            seen.append(kwargs.get("trace_config"))
            return await super().execute(tool_call, **kwargs)

    monkeypatch.setattr(agent_mod, "ToolRegistry", _SpyRegistry)
    node = make_ticket_confirm_node(_settings())
    tk = Toolkit([fake_create_ticket], tool_specs=_write_specs())
    out = await node({"pending_write_tool_call": dict(_PENDING_TICKET)}, _config(tk, cid="88"))

    assert "TK-1001" in out["messages"][0].content
    (trace_config,) = seen
    assert trace_config["configurable"]["thread_id"] == "88"
