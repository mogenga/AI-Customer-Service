# tests/test_graph_service.py
"""GraphChatService 服务层桥(Task 8/11):真 build_graph + ScriptedChatModel + InMemorySessionStore。

ch05 五用例钉服务层四职责:重启重灌(checkpointer 空 → store 历史裁剪作种子进
LLM)、正常轮由 log_turn 落库(service finally 零重复追加)、中途炸部分保存(ch01
契约)、事件桥逐字透传。ch06 起事件桥换双流(stream_mode=["custom","updates"],
列表形态 chunk 是 (mode, payload) 元组,Task 10 builder 测试实测钉死),新增 HITL
四职责:订单卡片 __interrupt__ 翻译成 order_options 帧、stream_resume 续跑落库、
无中断 resume 报 NoPendingInterruptError、暂停中发新消息丢弃待定 thread。每用例
显式新 InMemorySaver,互不污染(重灌/丢弃语义依赖「checkpointer 空」前提)。
"""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from app.core.config import Settings
from app.graph.builder import build_graph
from app.graph.prompts import AFTER_SALES_CANCEL_REPLY, CHITCHAT_REPLY
from app.graph.state import Toolkit
from app.services.context_store import ContextRow, ContextSnapshot
from app.services.graph_service import GraphChatService, NoPendingInterruptError
from app.services.session_store import InMemorySessionStore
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
                  toolkit_builder=None):
    """service + 真 build_graph:意图与 agent 分喂两个 ScriptedChatModel(intent_llm 参,
    scripted 无跨段次序耦合,先例:tests/test_graph_builder.py)。toolkit_builder 可按
    用例替换(售后路要检索出证据才能进 Agent)。"""
    intent_model = ScriptedChatModel(scripted=[AIMessage(content=intent_json)])
    agent_model = ScriptedChatModel(scripted=list(agent_scripted or []))
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(), store=store,
                        checkpointer=InMemorySaver(), intent_llm=intent_model)
    service = GraphChatService(graph, store, _settings(), toolkit_builder or _no_tools)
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
