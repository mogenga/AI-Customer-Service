# tests/test_graph_service.py
"""GraphChatService 服务层桥(Task 8/11):真 build_graph + ScriptedChatModel + InMemorySessionStore。

ch05 五用例钉服务层四职责:重启重灌(checkpointer 空 → store 历史裁剪作种子进
LLM)、正常轮由 log_turn 落库(service finally 零重复追加)、中途炸部分保存(ch01
契约)、事件桥逐字透传。ch06 起事件桥换双流(stream_mode=["custom","updates"],
列表形态 chunk 是 (mode, payload) 元组,Task 10 builder 测试实测钉死),新增 HITL
四职责:订单卡片 __interrupt__ 翻译成 order_options 帧、stream_resume 续跑落库、
无中断 resume 报 NoPendingInterruptError、暂停中发新消息丢弃待定 thread。ch08 Task 8
追加:中断帧按 type 分派(order_options / ticket_preview / 未知类型只 WARN 不发帧但
仍标暂停),以及放弃工单预览时补一条「权限拒绝」审计(审计失败只 WARN,thread 照删)。
每用例显式新 InMemorySaver,互不污染(重灌/丢弃语义依赖「checkpointer 空」前提)。
"""
import json
import logging
from types import SimpleNamespace
from typing import Literal

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Interrupt

from app.core.config import Settings
from app.graph.builder import build_graph
from app.graph.prompts import AFTER_SALES_CANCEL_REPLY, CHITCHAT_REPLY
from app.graph.state import Toolkit
from app.services.context_store import ContextRow, ContextSnapshot
from app.services.graph_service import GraphChatService, NoPendingInterruptError
from app.services.session_store import InMemorySessionStore
from app.tools.catalog import ToolSpec
from tests.fakes import ScriptedChatModel


def _settings(**over) -> Settings:
    kw = {
        "_env_file": None,  # 屏蔽 .env:单测封闭(先例:tests/test_graph_builder.py)
        "llm_base_url": "https://api.test/v1",
        "llm_api_key": "sk-test",
        "llm_model": "test-model",
    }
    kw.update(over)
    return Settings(**kw)


async def _no_tools(cid: str, message: str) -> Toolkit:
    """最简 toolkit_builder:零业务工具零检索(先例:test_graph_builder 的 Toolkit([], None, None))。
    ch08 起 builder 是协程(GraphChatService await 它),测试 fake 同形。"""
    return Toolkit([], None, None)


def _make_service(intent_json: str, agent_scripted: list[AIMessage] | None = None,
                  toolkit_builder=None, audit_repo=None):
    """service + 真 build_graph:意图与 agent 分喂两个 ScriptedChatModel(intent_llm 参,
    scripted 无跨段次序耦合,先例:tests/test_graph_builder.py)。toolkit_builder 可按
    用例替换(售后路要检索出证据才能进 Agent)。"""
    intent_model = ScriptedChatModel(scripted=[AIMessage(content=intent_json)])
    agent_model = ScriptedChatModel(scripted=list(agent_scripted or []))
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(), store=store,
                        checkpointer=InMemorySaver(), intent_llm=intent_model)
    service = GraphChatService(graph, store, _settings(), toolkit_builder or _no_tools,
                               audit_repo=audit_repo)
    return service, store, intent_model, agent_model


def make_fake_query_faq(payload: str):
    """@tool 包固定出参假检索(先例:tests/test_graph_builder.py 同调用面)。"""

    @tool
    async def fake_query_faq(keyword: str, category: str = "") -> str:
        """固定出参的假检索工具(单测用)。"""
        return payload

    return fake_query_faq


async def test_ensure_conversation_passthrough():
    """ensure_conversation 透传 store:routes_chat 调用面不变(ch02 契约)。"""
    service, store, _, _ = _make_service('{"intent": "闲聊", "confidence": 0.9}')
    cid = await service.ensure_conversation(None, "guest")
    assert cid.startswith("c-")
    assert await store.exists(cid)
    # 给了 hint 就沿用(哪怕没见过),InMemorySessionStore 语义
    assert await service.ensure_conversation("fixed-cid", "guest") == "fixed-cid"


async def test_rehydrate_seeds_history_into_llm():
    """重启形态:checkpointer 空但 store 有历史 → 历史裁剪作种子,进 agent 的消息
    含两轮历史文本(验收 2 的测试面)。"""
    service, store, intent_model, agent_model = _make_service(
        '{"intent": "物流", "confidence": 0.9}', [AIMessage(content="您的订单已发货~")])
    await store.append("88", [HumanMessage(content="退货政策是什么"),
                              AIMessage(content="7 天无理由退货")])

    [ev async for ev in service.stream_reply("88", "现在物流到哪了")]

    seen = agent_model.seen[0]
    contents = [m.content for m in seen]
    assert isinstance(seen[0], SystemMessage)          # system 打头,不计数
    assert "退货政策是什么" in contents                # 重灌进来的历史
    assert "7 天无理由退货" in contents
    assert contents[-1] == "现在物流到哪了"            # 本轮原话殿后


async def test_normal_turn_persists_via_log_turn_not_service():
    """正常走完:store 历史 = 本轮一次落库且只含 D1 持久化种类(user 原话 + 无
    tool_calls 正文 AI;中间申请单与工具回执不落表),service finally 零重复追加。
    (ch06:售后意图走确定性子流程——「我要找人工」是政策问法 → query_faq 检索出
    证据 → 售后 Agent;假检索供证据让闸放行,验证售后意图不再被图丢弃、整轮照常经
    log_turn 落库)"""
    evidence = [{"question": "人工服务", "answer": "7x24 小时人工在线", "score": 0.9}]

    async def faq_tools(cid: str, message: str) -> Toolkit:
        payload = json.dumps({"results": evidence}, ensure_ascii=False)
        return Toolkit([], make_fake_query_faq(payload), None)

    service, store, intent_model, agent_model = _make_service(
        '{"intent": "售后", "confidence": 0.9}',
        [
            AIMessage(content="", tool_calls=[
                {"name": "suggest_actions", "args": {"options": ["human"]}, "id": "call_1"}]),
            AIMessage(content="已为您转接人工客服,请稍候~"),
        ],
        toolkit_builder=faq_tools)

    [ev async for ev in service.stream_reply("88", "我要找人工")]

    history = await store.get_history("88")
    assert [type(m).__name__ for m in history] == ["HumanMessage", "AIMessage"]
    assert history[0].content == "我要找人工"
    assert not history[-1].tool_calls
    assert history[-1].content == "已为您转接人工客服,请稍候~"


async def test_aborted_stream_saves_partial_text():
    """中途炸(ch01 契约):首段 delta 已流出、次段前上游炸 → store 仍新增
    [human, AIMessage(已流出文本)]。"""
    intent_model = ScriptedChatModel(scripted=[AIMessage(content='{"intent": "物流", "confidence": 0.9}')])
    agent_model = ScriptedChatModel(pieces=["您的订单 1001", "已发货,预计今日送达"], fail_at=1)
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(), store=store,
                        checkpointer=InMemorySaver(), intent_llm=intent_model)
    service = GraphChatService(graph, store, _settings(), _no_tools)

    got: list[dict] = []
    with pytest.raises(RuntimeError, match="upstream exploded"):
        async for ev in service.stream_reply("88", "订单 1001 到哪了"):
            got.append(ev)

    # 炸前那一帧事件已正常透传给消费方
    assert got[0] == {"type": "delta", "content": "您的订单 1001"}
    history = await store.get_history("88")
    assert [type(m).__name__ for m in history] == ["HumanMessage", "AIMessage"]
    assert history[0].content == "订单 1001 到哪了"
    assert history[1].content == "您的订单 1001"


class _MirrorSessionStore(InMemorySessionStore):
    """InMemorySessionStore + 与 DB messages 表同形的行镜像(对齐回归用)。

    append 时按落库过滤规则(user / 无 tool_calls 正文非空 AI)给消息编递增 id,
    镜像行即真库 MysqlContextStore 读到的形态(生产侧 id 由自增列产生)。
    """

    def __init__(self) -> None:
        super().__init__()
        self.rows: dict[str, list[ContextRow]] = {}
        self._next_id = 1

    async def append(self, conversation_id: str, messages) -> None:
        await super().append(conversation_id, messages)
        rows = self.rows.setdefault(conversation_id, [])
        for m in messages:
            if isinstance(m, HumanMessage):
                rows.append(ContextRow(self._next_id, "user", m.text))
            elif isinstance(m, AIMessage) and not m.tool_calls and m.text.strip():
                rows.append(ContextRow(self._next_id, "assistant", m.text))
            else:
                continue
            self._next_id += 1

    def row_count(self, conversation_id: str) -> int:
        return len(self.rows.get(conversation_id, []))


class _MirrorContextStore:
    """把 _MirrorSessionStore 的镜像行喂给 assemble_ctx 的上下文仓储(无 DB)。"""

    def __init__(self, store: _MirrorSessionStore) -> None:
        self._store = store

    async def load_context(self, conversation_id: str) -> ContextSnapshot:
        return ContextSnapshot(summary_upto=None, layer1_from=None, summary="",
                               rows=list(self._store.rows.get(conversation_id, [])))

    async def save_layer1_from(self, conversation_id: str, msg_id: int) -> None:
        raise AssertionError("本用例预算充裕,不应触发降级落锚")

    async def append_summary(self, conversation_id, from_msg_id, upto_msg_id, content) -> int:
        raise AssertionError("本用例不应触发后台摘要")


def _is_persisted_kind(m) -> bool:
    """D1 持久化种类口径(与 align/_persisted 同义):user 原话与无 tool_calls 正文 AI。"""
    return (isinstance(m, HumanMessage)
            or (isinstance(m, AIMessage) and not m.tool_calls and bool(m.text.strip())))


async def test_partial_save_syncs_checkpoint_across_aborts():
    """C1 回归(终审):断连部分保存把同一段 AI 文本同步进 checkpoint——两次中途炸后,
    DB 行与 checkpoint 持久化种类仍逐条对齐;下一轮问题殿后,旧部分回复绝不插到它之后。

    修复前:部分保存只落 MySQL,checkpoint 停在 Human,下轮 align 按下标配对整体错位,
    两次 abort 后 DB 超前的旧 partial 行被当「DB 超前尾」追加到本轮问题之后。"""
    intent_model = ScriptedChatModel(scripted=[
        AIMessage(content='{"intent": "物流", "confidence": 0.9}') for _ in range(5)])
    agent_model = ScriptedChatModel(pieces=["第一段半成品", "尾巴"], fail_at=1)
    store = _MirrorSessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(), store=store,
                        checkpointer=InMemorySaver(), intent_llm=intent_model,
                        ctx_store=_MirrorContextStore(store))
    service = GraphChatService(graph, store, _settings(), _no_tools)
    config = {"configurable": {"thread_id": "88"}}

    with pytest.raises(RuntimeError, match="upstream exploded"):
        [ev async for ev in service.stream_reply("88", "第一问")]     # abort 1(有半段文本)
    agent_model.fail_at = None
    agent_model.pieces = ["第二问的回答"]
    [ev async for ev in service.stream_reply("88", "第二问")]         # 正常轮
    agent_model.fail_at = 1
    agent_model.pieces = ["第二段半成品", "尾巴"]
    with pytest.raises(RuntimeError, match="upstream exploded"):
        [ev async for ev in service.stream_reply("88", "第三问")]     # abort 2
    agent_model.fail_at = None
    agent_model.pieces = ["第四问的回答"]
    [ev async for ev in service.stream_reply("88", "第四问")]         # 下一正常轮(断言窗口)

    seen_texts = [m.text for m in agent_model.seen[-1]]
    assert seen_texts[-1] == "第四问"                        # (ii) 本轮问题殿后
    assert "第一段半成品" in seen_texts and "第二段半成品" in seen_texts  # 部分回复同步进 checkpoint
    idx_question = seen_texts.index("第四问")
    assert all("半成品" not in t for t in seen_texts[idx_question + 1:])  # (i) 问题后无旧 partial

    state = (await graph.aget_state(config)).values
    assert state["model_history"][-1].text == "第四问"        # (ii) 组装产物尾条 = 本轮问题
    assert [m.text for m in state["model_history"]][:-1] == [
        "第一问", "第一段半成品", "第二问", "第二问的回答",
        "第三问", "第二段半成品"]                            # 两侧逐条对齐,不串位

    # (iii) DB 行与 checkpoint 持久化种类同长(修复前 DB 多出 2 条 partial 行)
    persisted_cp = [m for m in state["messages"] if _is_persisted_kind(m)]
    assert store.row_count("88") == len(persisted_cp) == 8


async def test_events_yielded_verbatim():
    """事件桥:闲聊题 → stream_reply 逐条 yield 出 writer 载荷(bare dict,逐字段全等)。"""
    service, store, intent_model, agent_model = _make_service('{"intent": "闲聊", "confidence": 0.9}')

    events = [ev async for ev in service.stream_reply("88", "在吗,随便聊聊")]

    assert events == [{"type": "reply", "text": CHITCHAT_REPLY, "kind": "chitchat"}]
    assert agent_model.seen == [] and agent_model.binds == []   # 闲聊路 agent 未执行


async def test_checkpointer_orphan_sanitized_next_turn():
    """R1 Important 端到端:checkpointer 残留孤儿半轮(断连落在 agent→tools 窗口的
    形态,update_state 等价注入),下轮 agent 喂模型的副本孤儿后有合成回执,残缺
    序列不回灌 400;消毒只动副本,checkpointer 终态零污染。"""
    intent_model = ScriptedChatModel(scripted=[AIMessage(content='{"intent": "物流", "confidence": 0.9}')])
    agent_model = ScriptedChatModel(scripted=[AIMessage(content="您的订单 1001 已发货~")])
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(), store=store,
                        checkpointer=InMemorySaver(), intent_llm=intent_model)
    toolkit = Toolkit([], None, None)
    config = {"configurable": {"thread_id": "88", "toolkit": toolkit}}
    await graph.aupdate_state(config, {"messages": [
        HumanMessage(content="订单 1001 到哪了"),
        AIMessage(content="", tool_calls=[
            {"name": "query_order", "args": {"order_id": "1001"}, "id": "call_x"}]),
    ]})

    async def _fixed(cid, msg):
        return toolkit

    service = GraphChatService(graph, store, _settings(), _fixed)
    [ev async for ev in service.stream_reply("88", "再问一次,订单 1001 到哪了")]

    # 位置敏感(R2):回执紧跟孤儿 AI,本轮 Human 在其后(OpenAI 协议合规序)
    assert [type(m).__name__ for m in agent_model.seen[0]] == [
        "SystemMessage", "HumanMessage", "AIMessage", "ToolMessage", "HumanMessage"]
    receipt = agent_model.seen[0][3]
    assert isinstance(receipt, ToolMessage)
    assert receipt.tool_call_id == "call_x"
    assert receipt.content == '{"error": "cancelled"}'
    # 只消毒副本:checkpointer 终态无 ToolMessage(孤儿序列不被回写),本轮正常收敛
    state_msgs = (await graph.aget_state(config)).values["messages"]
    assert [type(m).__name__ for m in state_msgs] == [
        "HumanMessage", "AIMessage", "HumanMessage", "AIMessage"]


async def test_aborted_stream_without_delta_saves_human_only():
    """R1 Minor①:abort 且零 delta(首块前即炸,一帧未出)→ store 只新增 [HumanMessage]
    (用户消息不丢,无空正文 AIMessage)。"""
    intent_model = ScriptedChatModel(scripted=[AIMessage(content='{"intent": "物流", "confidence": 0.9}')])
    agent_model = ScriptedChatModel(pieces=["您好"], fail_at=0)   # 首块前即炸
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(), store=store,
                        checkpointer=InMemorySaver(), intent_llm=intent_model)
    service = GraphChatService(graph, store, _settings(), _no_tools)

    got: list[dict] = []
    with pytest.raises(RuntimeError, match="upstream exploded"):
        async for ev in service.stream_reply("88", "订单到哪了"):
            got.append(ev)

    assert got == []   # 一帧未出
    history = await store.get_history("88")
    assert [type(m).__name__ for m in history] == ["HumanMessage"]
    assert history[0].content == "订单到哪了"


async def test_second_turn_skips_rehydrate_history_once():
    """R1 Minor②:同一 service 连发两轮,第一轮正常落 checkpointer 后第二轮不再从
    store 重灌(RF2 不重灌分支)——agent seen 里历史只出现一次(双灌会 count==2);
    顺带钉两轮零重复落库(完成标志位语义不回归)。"""
    intent_model = ScriptedChatModel(scripted=[
        AIMessage(content='{"intent": "物流", "confidence": 0.9}'), AIMessage(content='{"intent": "物流", "confidence": 0.9}')])
    agent_model = ScriptedChatModel(scripted=[
        AIMessage(content="第一批已发货~"), AIMessage(content="第二批也发货了~")])
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(), store=store,
                        checkpointer=InMemorySaver(), intent_llm=intent_model)
    service = GraphChatService(graph, store, _settings(), _no_tools)

    [ev async for ev in service.stream_reply("88", "第一批到哪了")]
    [ev async for ev in service.stream_reply("88", "第二批到哪了")]

    second = [m.content for m in agent_model.seen[1]]
    assert second.count("第一批到哪了") == 1   # 不重灌:checkpointer 历史只进一次
    assert second.count("第二批到哪了") == 1
    # 喂模型序列(跳过打头 SystemMessage):历史 Human+AI + 本轮 Human,恰好在场一次
    assert second[1:] == ["第一批到哪了", "第一批已发货~", "第二批到哪了"]
    # 两轮零重复落库:store 恰好完整两轮,无重复追加
    history = await store.get_history("88")
    assert [type(m).__name__ for m in history] == [
        "HumanMessage", "AIMessage", "HumanMessage", "AIMessage"]
    assert [m.content for m in history] == [
        "第一批到哪了", "第一批已发货~", "第二批到哪了", "第二批也发货了~"]


# ── ch06:服务层 HITL——中断翻译 / stream_resume / 待定丢弃 ─────────────────

def _order_options_toolkit(options: list[dict], business_tools=None, query_faq=None):
    """带订单卡片候选的 toolkit_builder(售后路暂停轮用;其余字段按需加装)。"""
    async def builder(cid: str, message: str) -> Toolkit:
        return Toolkit(list(business_tools or []), query_faq, None, order_options=options)
    return builder


@tool("query_order")
async def _fake_query_order(order_id: str) -> str:
    """查询订单(单测假件,先例:tests/test_graph_builder.py)。"""
    return json.dumps({"order_id": order_id, "status": "已签收"}, ensure_ascii=False)


async def test_order_card_turn_interrupts_without_partial_save():
    """订单卡片轮(暂停轮):退款退货意图 +「这个能退吗」(指代+售后词、无单号)→
    pick_order interrupt;服务层把 updates 流的 __interrupt__ 翻译成 order_options 帧
    (conversation_id 补上,items 原样);暂停流正常走完零异常,store 零落库(暂停轮
    不做部分保存),checkpointer 留下待定中断,agent 全程零沾边。"""
    options = [{"order_id": "1001", "title": "真无线降噪耳机", "status": "已签收",
                "amount": "¥599.00", "signed_at": "2026-10-15 14:30"}]
    service, store, intent_model, agent_model = _make_service(
        '{"intent": "退款退货", "confidence": 0.9}',
        toolkit_builder=_order_options_toolkit(options))

    events = [ev async for ev in service.stream_reply("88", "这个能退吗")]   # 正常走完不抛

    assert events == [{"type": "order_options", "conversation_id": "88", "items": options}]
    snapshot = await service.graph.aget_state({"configurable": {"thread_id": "88"}})
    assert snapshot.interrupts != []               # 待定中断挂在 checkpointer 上
    assert snapshot.next == ("after_sales_pick_order",)
    assert await store.get_history("88") == []     # 暂停轮零落库(不做部分保存)
    assert agent_model.seen == [] and agent_model.binds == []


async def test_resume_completes_turn_and_persists_exactly_one_turn():
    """resume 点选 1001:续跑事件桥逐帧透传(sources → actions(refund 附 order_id)
    → delta 按脚本次序),log_turn 恰落本轮一轮零重复;中断清空。"""
    evidence = [{"question": "七天无理由", "answer": "签收后 7 天内可退", "score": 0.9}]

    async def after_sales_tools(cid: str, message: str) -> Toolkit:
        payload = json.dumps({"results": evidence}, ensure_ascii=False)
        return Toolkit([_fake_query_order], make_fake_query_faq(payload), None,
                       order_options=[{"order_id": "1001", "title": "真无线降噪耳机",
                                       "status": "已签收", "amount": "¥599.00",
                                       "signed_at": "2026-10-15 14:30"}])

    service, store, intent_model, agent_model = _make_service(
        '{"intent": "退款退货", "confidence": 0.9}',
        [
            AIMessage(content="", tool_calls=[
                {"name": "suggest_actions", "args": {"options": ["refund"]}, "id": "call_1"}]),
            AIMessage(content="订单 1001 签收未满 7 天,支持无理由退货 [1]"),
        ],
        toolkit_builder=after_sales_tools)
    [ev async for ev in service.stream_reply("88", "这个能退吗")]   # 先挂起

    events = [ev async for ev in service.stream_resume("88", {"order_id": "1001"})]

    assert events == [
        {"type": "sources", "conversation_id": "88", "items": evidence},
        {"type": "actions", "options": ["refund"], "reason": "agent", "order_id": "1001"},
        {"type": "delta", "content": "订单 1001 签收未满 7 天,支持无理由退货 [1]"},
    ]
    # log_turn 恰落本轮一轮、无重复追加;D1:申请单 + 工具回执不落表,只剩原话 + 收敛
    history = await store.get_history("88")
    assert [type(m).__name__ for m in history] == ["HumanMessage", "AIMessage"]
    assert history[0].content == "这个能退吗"
    assert not history[-1].tool_calls
    assert "无理由退货" in history[-1].content
    snapshot = await service.graph.aget_state({"configurable": {"thread_id": "88"}})
    assert not snapshot.interrupts                 # resume 后中断清空


async def test_resume_without_pending_interrupt_raises():
    """resume 无待定中断(全新 thread,卡片早已失效)→ NoPendingInterruptError,
    带重新提问话术(路由层映射 409,spec §6.2)。"""
    service, store, _, _ = _make_service('{"intent": "闲聊", "confidence": 0.9}')

    with pytest.raises(NoPendingInterruptError, match="订单选择已失效"):
        [ev async for ev in service.stream_resume("88", {"order_id": "1001"})]


async def test_new_message_discards_pending_interrupt_and_completes():
    """暂停中发新消息(不带 resume):服务层丢弃待定 thread(删 checkpointer 状态,
    日志 [service] pending interrupt discarded)后按新轮处理——重灌判定接管,新消息
    正常走完;store 只剩新轮一问一答,被弃轮的 human 消息随 checkpoint 一并消失。"""
    intent_model = ScriptedChatModel(scripted=[
        AIMessage(content='{"intent": "退款退货", "confidence": 0.9}'),
        AIMessage(content='{"intent": "闲聊", "confidence": 0.9}'),
    ])
    agent_model = ScriptedChatModel(scripted=[])
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(), store=store,
                        checkpointer=InMemorySaver(), intent_llm=intent_model)
    service = GraphChatService(graph, store, _settings(),
                               _order_options_toolkit([{"order_id": "1001", "title": "真无线降噪耳机"}]))

    [ev async for ev in service.stream_reply("88", "这个能退吗")]     # 暂停轮
    snapshot = await graph.aget_state({"configurable": {"thread_id": "88"}})
    assert snapshot.interrupts != []

    events = [ev async for ev in service.stream_reply("88", "在吗,随便聊聊")]   # 新消息

    assert events == [{"type": "reply", "text": CHITCHAT_REPLY, "kind": "chitchat"}]
    snapshot = await graph.aget_state({"configurable": {"thread_id": "88"}})
    assert not snapshot.interrupts                 # 旧中断随 checkpoint 删除而消失
    history = await store.get_history("88")
    assert [m.content for m in history] == ["在吗,随便聊聊", CHITCHAT_REPLY]


async def test_cancel_resume_persists_fixed_reply():
    """取消 resume:{"cancelled": true} → 固定话术出口(kind=after_sales_cancelled,
    agent 零沾边),log_turn 恰落一轮 [Human, AI(取消话术)]。"""
    service, store, intent_model, agent_model = _make_service(
        '{"intent": "退款退货", "confidence": 0.9}',
        toolkit_builder=_order_options_toolkit([{"order_id": "1001", "title": "真无线降噪耳机"}]))
    [ev async for ev in service.stream_reply("88", "这个能退吗")]     # 先挂起

    events = [ev async for ev in service.stream_resume("88", {"cancelled": True})]

    assert events == [{"type": "reply", "text": AFTER_SALES_CANCEL_REPLY,
                       "kind": "after_sales_cancelled"}]
    assert agent_model.seen == [] and agent_model.binds == []
    history = await store.get_history("88")
    assert [type(m).__name__ for m in history] == ["HumanMessage", "AIMessage"]
    assert history[-1].content == AFTER_SALES_CANCEL_REPLY


# ── ch08 Task 8:中断翻译分派 / 放弃预览补审计 ──────────────────────────────

class _FakeGraph:
    """鸭子型假图:只实现服务层用到的面(aget_state / astream / checkpointer),
    便于直接喂任意 __interrupt__ 载荷(真图只会从节点里产出两种确定 value)。
    error 非 None → 吐完 updates 后抛(钉中断后的异常路径)。"""

    def __init__(self, updates: list[dict], *, state=None, error=None) -> None:
        self._updates = updates
        self._error = error
        self._state = state if state is not None else SimpleNamespace(
            interrupts=[], values={}, next=())
        self.checkpointer = self
        self.deleted: list[str] = []

    async def aget_state(self, config):
        return self._state

    async def astream(self, graph_input, config, stream_mode):
        for chunk in self._updates:
            yield "updates", chunk
        if self._error is not None:
            raise self._error

    async def adelete_thread(self, thread_id):
        self.deleted.append(thread_id)


def _fake_service(updates: list[dict], *, state=None, audit_repo=None, error=None):
    """GraphChatService + 假图(无需 build_graph:本组用例只钉服务层翻译/审计)。"""
    graph = _FakeGraph(updates, state=state, error=error)
    service = GraphChatService(graph, InMemorySessionStore(), _settings(), _no_tools,
                               audit_repo=audit_repo)
    return service, graph


def _interrupt_chunk(value: dict) -> dict:
    return {"__interrupt__": (Interrupt(value=value),)}


async def test_ticket_preview_translated_from_interrupt():
    """updates 流 __interrupt__ value type=ticket_preview → 事件帧字段齐全
    (conversation_id 服务层补,type/ticket_type/description 原样)。"""
    service, _ = _fake_service([_interrupt_chunk(
        {"type": "ticket_preview", "ticket_type": "售后", "description": "耳机坏了,要换新"})])

    events = [ev async for ev in service.stream_reply("88", "帮我建个工单")]

    assert events == [{"type": "ticket_preview", "conversation_id": "88",
                       "ticket_type": "售后", "description": "耳机坏了,要换新"}]


async def test_order_options_translation_unchanged():
    """配送分派不改 order_options 既有语义(回归钉):items 原样、conversation_id 补上。"""
    options = [{"order_id": "1001", "title": "真无线降噪耳机"}]
    service, _ = _fake_service([_interrupt_chunk({"type": "order_options", "items": options})])

    events = [ev async for ev in service.stream_reply("88", "这个能退吗")]

    assert events == [{"type": "order_options", "conversation_id": "88", "items": options}]


async def test_unknown_interrupt_type_dropped(caplog):
    """value type=foo(或缺失)→ WARN、不发任何事件;但 paused 仍置 True——线程确实
    挂起,不标记暂停就会被误当异常路径做部分保存。用「中断后流再抛异常」钉行为:
    paused=True → finally 零落库;paused 丢失则会落 [Human](红)。"""
    service, _ = _fake_service([_interrupt_chunk({"type": "foo", "items": [1]})],
                               error=RuntimeError("stream broke after interrupt"))

    with caplog.at_level(logging.WARNING, logger="app.services.graph_service"):
        with pytest.raises(RuntimeError, match="stream broke"):
            [ev async for ev in service.stream_reply("88", "随便问问")]

    warns = [r for r in caplog.records
             if r.levelno >= logging.WARNING and "foo" in r.getMessage()]
    assert warns                                          # 未知类型有 WARN
    assert await service.store.get_history("88") == []    # paused=True → 零部分保存


async def test_missing_interrupt_type_dropped():
    """value 无 type 键 → 同未知类型:不发事件,但 paused 仍标记(中断后流再炸 →
    零部分保存,证明未被当作异常结束路径)。"""
    service, _ = _fake_service([_interrupt_chunk({"items": [1]})],
                               error=RuntimeError("stream broke after interrupt"))

    with pytest.raises(RuntimeError, match="stream broke"):
        [ev async for ev in service.stream_reply("88", "随便问问")]

    assert await service.store.get_history("88") == []


class _RecordingAuditRepo:
    """audit_repo 假件:记下 log 的 kwargs;可令其抛错(审计失败路径)。"""

    def __init__(self, *, fail: bool = False) -> None:
        self.calls: list[dict] = []
        self.fail = fail

    async def log(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("audit db down")


_PENDING_TICKET = {"name": "create_ticket",
                   "args": {"description": "耳机坏了,要换新", "ticket_type": "售后"},
                   "id": "call_2"}


async def test_abandoned_preview_audited_as_permission_denied():
    """Review Focus 1:checkpoint 有 pending_write_tool_call → 发新消息(放弃确认)→
    审计恰一条 status=「权限拒绝」,error_message 含「放弃」,工具名/id/参数取自
    pending;thread 照常删除。(新轮正常走完全景见下方真图端到端用例。)"""
    paused_state = SimpleNamespace(
        interrupts=[Interrupt(value={"type": "ticket_preview"})],
        values={"pending_write_tool_call": dict(_PENDING_TICKET)}, next=("ticket_confirm",))
    audit = _RecordingAuditRepo()
    service, graph = _fake_service([], state=paused_state, audit_repo=audit)

    [ev async for ev in service.stream_reply("88", "算了,不建了")]

    (row,) = audit.calls
    assert row["status"] == "权限拒绝"
    assert "放弃" in row["error_message"]
    assert row["tool_name"] == "create_ticket"
    assert row["tool_call_id"] == "call_2"
    assert row["arguments"] == _PENDING_TICKET["args"]
    assert row["conversation_id"] == "88"
    assert row["tool_source"] == "builtin" and row["mcp_server"] is None
    assert graph.deleted == ["88"]                    # thread 照常删除


async def test_abandon_without_pending_write_skips_audit():
    """订单卡片中断(无 pending 写调用)被放弃 → 不补审计(只读卡片无「权限拒绝」
    可言),thread 照常删除。"""
    paused_state = SimpleNamespace(
        interrupts=[Interrupt(value={"type": "order_options", "items": []})],
        values={"pending_write_tool_call": None}, next=("after_sales_pick_order",))
    audit = _RecordingAuditRepo()
    service, graph = _fake_service([], state=paused_state, audit_repo=audit)

    [ev async for ev in service.stream_reply("88", "算了,换个问题")]

    assert audit.calls == []
    assert graph.deleted == ["88"]


async def test_abandon_audit_failure_still_deletes_thread(caplog):
    """审计写失败只 WARN,绝不反向拦住 thread 删除(审计是旁路,spec:不得拦执行)。"""
    paused_state = SimpleNamespace(
        interrupts=[Interrupt(value={"type": "ticket_preview"})],
        values={"pending_write_tool_call": dict(_PENDING_TICKET)}, next=("ticket_confirm",))
    audit = _RecordingAuditRepo(fail=True)
    service, graph = _fake_service([], state=paused_state, audit_repo=audit)

    with caplog.at_level(logging.WARNING, logger="app.services.graph_service"):
        [ev async for ev in service.stream_reply("88", "算了,不建了")]

    assert graph.deleted == ["88"]                    # 删除照常
    assert [r for r in caplog.records if r.levelno >= logging.WARNING]


# ── ch08 Task 8:真图端到端(写确认中断 → 新消息放弃 → 补审计)──────────────

@tool("create_ticket")
async def _fake_create_ticket(description: str,
                              ticket_type: Literal["售后", "投诉", "咨询"]) -> str:
    """创建人工工单(单测假件;kind=write 由 ToolSpec 标)。"""
    return json.dumps({"ticket_no": "TK-1001", "status": "待处理"}, ensure_ascii=False)


def _write_ticket_toolkit() -> Toolkit:
    specs = {s.name: s for s in (ToolSpec.make(_fake_create_ticket, kind="write"),)}
    return Toolkit(business_tools=[_fake_create_ticket], tool_specs=specs)


async def test_real_graph_ticket_preview_then_abandon_audits():
    """端到端:业务路模型发起 create_ticket → tools 暂存 → ticket_confirm 真 interrupt →
    服务层翻译出 ticket_preview 帧(不再误译成 order_options);挂起中发新消息(放弃)→
    恰一条「权限拒绝」审计(工具名/id/参数来自 checkpoint)+ thread 删除 + 新轮走完。"""
    audit = _RecordingAuditRepo()

    async def builder(cid: str, message: str) -> Toolkit:
        return _write_ticket_toolkit()

    service, store, intent_model, agent_model = _make_service(
        '{"intent": "订单", "confidence": 0.9}',
        [AIMessage(content="", tool_calls=[
            {"name": "create_ticket", "args": {"description": "耳机坏了,要换新",
                                              "ticket_type": "售后"}, "id": "call_2"}])],
        toolkit_builder=builder, audit_repo=audit)

    first = [ev async for ev in service.stream_reply("88", "帮我建个工单,耳机坏了")]

    assert first == [{"type": "ticket_preview", "conversation_id": "88",
                      "ticket_type": "售后", "description": "耳机坏了,要换新"}]
    snapshot = await service.graph.aget_state({"configurable": {"thread_id": "88"}})
    assert snapshot.next == ("ticket_confirm",)
    assert snapshot.values["pending_write_tool_call"]["name"] == "create_ticket"
    assert audit.calls == []                          # 挂起不动审计

    # 放弃:发新消息(闲聊意图脚本已消费完,补一条意图脚本给第二轮)
    intent_model.scripted.append(AIMessage(content='{"intent": "闲聊", "confidence": 0.9}'))
    [ev async for ev in service.stream_reply("88", "算了,不建了")]

    (row,) = audit.calls
    assert row["status"] == "权限拒绝" and row["error_message"] == "用户放弃确认"
    assert row["tool_name"] == "create_ticket" and row["tool_call_id"] == "call_2"
    assert row["arguments"] == {"description": "耳机坏了,要换新", "ticket_type": "售后"}
    snapshot = await service.graph.aget_state({"configurable": {"thread_id": "88"}})
    assert not snapshot.interrupts                    # 旧中断随 thread 删除消失
    assert [m.content for m in await store.get_history("88")] == [
        "算了,不建了", CHITCHAT_REPLY]
