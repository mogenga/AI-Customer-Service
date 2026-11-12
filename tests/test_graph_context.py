# tests/test_graph_context.py
"""assemble_ctx 节点集成(Task 8):图拓扑首站产出 ctx_* 三键 + 服务层不截断重灌。

钉的是节点与图的接线语义,不掺真模型/真外呼(spec §3/§4):
- InMemory 退化形态(ctx_store=None):无锚点无行 → 层 2 空、全量层 1 + in-flight 原文,
  行为正确性不依赖 DB(spec §4-6);
- 降级+触发:层 1 超预算整轮批退(save_layer1_from 落新锚点 + D17「层1 降级 X→Y」行),
  层 2 渲染超预算 kick_off 起后台摘要(from/upto/old_summary/est_tokens/layer2_budget
  实参对上;单飞/五态留痕归 Summarizer,节点不重复记 summary 行);
- 绝不向图抛异常:store 读炸 → 三键空值退化,本轮照常走完(预处理同款纪律);
- 服务层重灌不截断:checkpointer 空 → store 完整历史作种子(3000 截断退役,裁剪归组装)。

全假件:模型 ScriptedChatModel(先例 tests/test_graph_builder.py);summarizer 用测试文件内
假件(只记 kick_off 实参,不碰真 Summarizer);context store 用 InMemoryContextStore。
"""
import logging

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.core.config import Settings
from app.core.tokens import count_tokens
from app.graph.builder import build_graph
from app.graph.prompts import CHITCHAT_REPLY
from app.graph.state import Toolkit
from app.services.context_budget import compute_history_budget
from app.services.context_store import ContextRow, InMemoryContextStore
from app.services.session_store import InMemorySessionStore
from tests.fakes import ScriptedChatModel


# ── 造数与假件 ───────────────────────────────────────────────────────

def _settings(**over) -> Settings:
    kw = {
        "_env_file": None,  # 屏蔽 .env:单测封闭(先例:tests/test_graph_builder.py)
        "llm_base_url": "https://api.test/v1",
        "llm_api_key": "sk-test",
        "llm_model": "test-model",
    }
    kw.update(over)
    return Settings(**kw)


def _squeezed_settings(**over) -> Settings:
    """两层预算挤小的演示配置:滑窗 200 → 层 1 = 层 2 = 100(几百字历史即双双超限)。"""
    kw = dict(
        model_context_window=300,
        max_output_tokens=50,
        max_user_input_tokens=50,
        agent_max_steps=0,           # ×tool_result_max_tokens = 0(本测不走 agent)
        system_reserve_tokens=0,
        rerank_top_k=1,              # ge=1:证据预留归零靠 item=0,不靠 K=0
        evidence_item_reserve_tokens=0,
        summary_reserve_tokens=0,
        safety_margin_tokens=0,
        layer1_ratio=0.5,
    )
    kw.update(over)
    return _settings(**kw)


def _input(message: str) -> dict:
    """input 显式给全二十五键(ch09 服务层同款;三键初值由 assemble_ctx 图内整键覆盖)。"""
    return {
        "messages": [HumanMessage(message)],
        "user_message": message,
        "resolved_question": "",
        "intent": None,
        "intent_confidence": None,
        "route": None,
        "evidence": None,
        "evidence_ok": None,
        "evidence_pooled": None,
        "evidence_confidence": None,
        "reply_text": None,
        "agent_steps": 0,
        "agent_tokens": 0,
        "suggested_actions": [],
        "after_sales_scope": None,
        "order_id": None,
        "order_data": None,
        "order_lookup_ok": None,
        "expanded_queries": [],
        "after_sales_cancelled": None,
        "turn_messages": [],
        "ctx_summary": "",
        "model_history": [],
        "ctx_meta": {},
        "pending_write_tool_call": None,
    }


def _config(toolkit: Toolkit, cid: str = "88") -> dict:
    return {"configurable": {"thread_id": cid, "toolkit": toolkit}}


def _long_text(tag: str, chars: int = 400) -> str:
    """几百字的变化文本(不用纯重复串:cl100k 对重复串 BPE 压缩重,token 断言会失真)。"""
    words = ["订单", "退货", "运费", "发货", "手机号", "包装", "退款", "审核", "工作日",
             "原路退回", "发票", "优惠券", "签收", "物流", "地址", "备注", "售后", "政策"]
    parts: list[str] = []
    i = 0
    while sum(len(p) for p in parts) < chars:
        parts.append(f"第{tag}轮{words[i % len(words)]}事宜{i}号")
        i += 1
    return "".join(parts)


class RecordingStore(InMemoryContextStore):
    """记录 save_layer1_from 调用的内存 store(降级锚点持久化的观测点)。"""

    def __init__(self) -> None:
        super().__init__()
        self.saved: list[tuple[str, int]] = []

    async def save_layer1_from(self, conversation_id: str, msg_id: int) -> None:
        self.saved.append((conversation_id, msg_id))
        await super().save_layer1_from(conversation_id, msg_id)


class FakeSummarizer:
    """kick_off 假件:只记实参并返回 True(五态留痕/单飞归真 Summarizer,Task 7 已验)。"""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def kick_off(self, conversation_id: str, batch_text: str, from_msg_id: int,
                 upto_msg_id: int, old_summary: str, *, est_tokens: int,
                 layer2_budget: int) -> bool:
        self.calls.append({
            "conversation_id": conversation_id, "batch_text": batch_text,
            "from_msg_id": from_msg_id, "upto_msg_id": upto_msg_id,
            "old_summary": old_summary, "est_tokens": est_tokens,
            "layer2_budget": layer2_budget,
        })
        return True


class ExplodingStore:
    """load_context 必炸的 store(不炸图退化契约的观测点)。"""

    async def load_context(self, conversation_id: str):
        raise RuntimeError("db down")


def _chitchat_graph(settings: Settings, *, ctx_store=None, summarizer=None):
    """闲聊题整机图:两轮脚本 + checkpointer InMemorySaver(逐用例隔离)。"""
    intent_model = ScriptedChatModel(scripted=[
        AIMessage(content='{"intent": "闲聊", "confidence": 0.9}'),
        AIMessage(content='{"intent": "闲聊", "confidence": 0.9}'),
    ])
    agent_model = ScriptedChatModel(scripted=[])
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=settings, store=store,
                        checkpointer=InMemorySaver(), intent_llm=intent_model,
                        ctx_store=ctx_store, summarizer=summarizer)
    return graph, store


# ── 绑定测试 1:InMemory 退化形态(无 store)───────────────────────────

async def test_assemble_node_degrades_without_store():
    """ctx_store=None 两轮对话:第二轮 ctx_meta 在场、model_history = 首轮消息+本轮原文
    (层 2 空、全量层 1 + in-flight),回复照常流出(spec §4-6 行为不依赖 DB)。"""
    graph, store = _chitchat_graph(_settings(), ctx_store=None)
    config = _config(Toolkit([], None, None), cid="77")

    first = await graph.ainvoke(_input("在吗,随便聊聊"), config)
    assert first["reply_text"] == CHITCHAT_REPLY          # 第一轮照常

    events: list[dict] = []
    async for chunk in graph.astream(_input("再陪你聊会儿"), config, stream_mode="custom"):
        events.append(chunk)
    assert any(e.get("type") == "reply" and e.get("text") == CHITCHAT_REPLY
               for e in events)                           # 第二轮回复照常流出

    state = (await graph.aget_state(config)).values
    assert state["ctx_summary"] == ""                     # 无梗概投影
    # 全量层 1 + in-flight:首轮 Human+AI 与本轮 Human 原文按序全在
    assert [m.content for m in state["model_history"]] == [
        "在吗,随便聊聊", CHITCHAT_REPLY, "再陪你聊会儿"]
    meta = state["ctx_meta"]
    assert set(meta) == {"summary_upto", "layer1_from", "layer1_tokens",
                         "layer2_tokens", "demoted", "summary_fired"}
    assert meta["summary_upto"] is None and meta["layer1_from"] is None
    assert meta["layer2_tokens"] == 0
    assert meta["demoted"] is False and meta["summary_fired"] is False
    assert meta["layer1_tokens"] == 0                     # 无行无带:全部在途不计账(assemble 契约)


# ── 绑定测试 2:降级落锚 + 触发后台摘要 ────────────────────────────────

async def test_assemble_node_demotes_and_fires_summary(caplog):
    """层 1 预算挤小:整轮批退(save_layer1_from 收新锚点 + 日志「层1 降级 X→Y」),
    层 2 渲染超限 kick_off(batch_from/upto/old_summary/est_tokens/layer2_budget 实参对上)。"""
    cid = "88"
    ctx_store = RecordingStore()
    ctx_store.seed(cid, [
        ContextRow(1, "user", _long_text("一")), ContextRow(2, "assistant", _long_text("一")),
        ContextRow(3, "user", _long_text("二")), ContextRow(4, "assistant", _long_text("二")),
        ContextRow(5, "user", _long_text("三")), ContextRow(6, "assistant", _long_text("三")),
    ])
    await ctx_store.save_layer1_from(cid, 0)              # 层 1 锚点初值(全量在层 1)
    await ctx_store.append_summary(cid, 0, 0, "旧梗概投影")  # 层 3 在场才有降级去处
    ctx_store.saved.clear()                               # 建数据用的落锚不记,只记节点降级
    summarizer = FakeSummarizer()
    settings = _squeezed_settings()
    graph, _store = _chitchat_graph(settings, ctx_store=ctx_store, summarizer=summarizer)
    config = _config(Toolkit([], None, None), cid=cid)
    # checkpoint 预置三轮已持久化消息(对齐 rows 1..6),本轮 Human 为在途
    await graph.aupdate_state(config, {"messages": [
        HumanMessage(_long_text("一")), AIMessage(_long_text("一")),
        HumanMessage(_long_text("二")), AIMessage(_long_text("二")),
        HumanMessage(_long_text("三")), AIMessage(_long_text("三")),
    ]})

    with caplog.at_level(logging.INFO, logger="app.graph.nodes.context"):
        result = await graph.ainvoke(_input("在吗"), config)

    budget = compute_history_budget(settings)
    assert budget.layer1 == 100 and budget.layer2 == 100  # 挤小生效(神圣断言防配置漂移)

    # 降级:锚点持久化到「最老可退轮的最后一条 msg_id」= 4(层 1 只剩问三/答三轮)
    assert ctx_store.saved == [(cid, 4)]
    assert result["ctx_meta"]["demoted"] is True
    assert result["ctx_meta"]["layer1_from"] == 4
    assert "层1 降级 0→4" in caplog.text                  # D17 降级行(X=降级前锚点,Y=新)

    # 触发:kick_off 恰一次,实参逐项对上(五态留痕归 Summarizer,节点不记 summary 行)
    assert len(summarizer.calls) == 1
    call = summarizer.calls[0]
    assert call["conversation_id"] == cid
    assert call["batch_text"].startswith("用户: ")         # 批次渲染文本(D6 半压形态)
    assert call["from_msg_id"] == 1                        # 层 2 最小 msg_id
    assert call["upto_msg_id"] == 4                        # 降级后现行 layer1_from
    assert call["old_summary"] == "旧梗概投影"             # 降级前投影字符串
    assert call["est_tokens"] == result["ctx_meta"]["layer2_tokens"] > 0
    assert call["layer2_budget"] == budget.layer2
    assert result["ctx_meta"]["summary_fired"] is True

    # 组装产物:退出轮已半压渲染(答截 60 字),层 1 原文 + 在途收尾
    history = result["model_history"]
    assert len(history) == 7
    assert "……" in history[1].content                      # 层 2 长正文截断
    assert history[4].content == _long_text("三")           # 层 1 原文
    assert history[-1].content == "在吗"                    # 本轮在途殿后


# ── 新会话锚点双 NULL:装配侧归一为 0,级联才能起步 ────────────────────

def _seed_fresh_conversation(cid: str, ctx_store: RecordingStore) -> None:
    """播种一个全新会话:有消息行、但两锚点皆 None、无摘要段(真库新会话形态)。

    seed 只建行与空的锚点/段表,不调 save_layer1_from / append_summary——
    与人工预置锚点的 test_assemble_node_demotes_and_fires_summary 相对照。"""
    ctx_store.seed(cid, [
        ContextRow(1, "user", _long_text("一")), ContextRow(2, "assistant", _long_text("一")),
        ContextRow(3, "user", _long_text("二")), ContextRow(4, "assistant", _long_text("二")),
        ContextRow(5, "user", _long_text("三")), ContextRow(6, "assistant", _long_text("三")),
    ])


async def test_new_conversation_demotes_without_anchor_seed():
    """新会话(summary_upto/layer1_from 双 NULL,无人为灌锚)层 1 超预算 → 仍整轮批退。

    修复前 `_demote_turns` 的 None 守卫把新会话与 InMemory 退化混为一谈:降级永不发生 →
    layer1_from 永不落库 → 层 2 永不存在 → 摘要永不触发,整条级联死锁。
    修复后装配侧把 summary_upto 归一为 0(「尚未压过任何摘要」),降级照常。"""
    cid = "89"
    ctx_store = RecordingStore()
    _seed_fresh_conversation(cid, ctx_store)
    graph, _store = _chitchat_graph(_squeezed_settings(), ctx_store=ctx_store)
    config = _config(Toolkit([], None, None), cid=cid)
    # checkpoint 预置三轮已持久化消息(对齐 rows 1..6),本轮 Human 为在途
    await graph.aupdate_state(config, {"messages": [
        HumanMessage(_long_text("一")), AIMessage(_long_text("一")),
        HumanMessage(_long_text("二")), AIMessage(_long_text("二")),
        HumanMessage(_long_text("三")), AIMessage(_long_text("三")),
    ]})

    result = await graph.ainvoke(_input("在吗"), config)

    # 降级发生并落库:最老可退两轮批退后锚点 = 4(与预置锚点用例同数据同期望)
    assert result["ctx_meta"]["demoted"] is True
    assert result["ctx_meta"]["layer1_from"] == 4
    assert ctx_store.saved == [(cid, 4)]
    # 归一只是装配内存行为:本节点不写 summary_upto,锚点仍 NULL(首段摘要落表才推进)
    snap = await ctx_store.load_context(cid)
    assert snap.summary_upto is None
    assert snap.layer1_from == 4          # 唯一落库的是降级锚点


async def test_new_conversation_triggers_summary_after_demotion():
    """新会话归一后同一轮就能走完整条级联:降级腾出层 2 → 渲染超层 2 预算 → kick_off。

    修复前层 2 永不存在(锚点双 NULL),`summary_fired` 恒 False、kick_off 零调用。"""
    cid = "91"
    ctx_store = RecordingStore()
    _seed_fresh_conversation(cid, ctx_store)
    summarizer = FakeSummarizer()
    graph, _store = _chitchat_graph(_squeezed_settings(), ctx_store=ctx_store,
                                    summarizer=summarizer)
    config = _config(Toolkit([], None, None), cid=cid)
    await graph.aupdate_state(config, {"messages": [
        HumanMessage(_long_text("一")), AIMessage(_long_text("一")),
        HumanMessage(_long_text("二")), AIMessage(_long_text("二")),
        HumanMessage(_long_text("三")), AIMessage(_long_text("三")),
    ]})

    result = await graph.ainvoke(_input("在吗"), config)

    assert result["ctx_meta"]["demoted"] is True
    assert result["ctx_meta"]["summary_fired"] is True
    assert len(summarizer.calls) == 1
    call = summarizer.calls[0]
    assert call["conversation_id"] == cid
    assert call["from_msg_id"] >= 1        # 层 2 最小 msg_id(新会话从第一条起)
    assert call["upto_msg_id"] == 4        # 降级后现行 layer1_from
    assert call["old_summary"] == ""       # 新会话无旧梗概投影
    assert call["est_tokens"] == result["ctx_meta"]["layer2_tokens"] > 0


async def test_new_conversation_normalization_is_not_persisted():
    """归一不落库:预算装得下(无降级、无摘要)→ 节点跑完 store 两锚点仍双 NULL。

    落库只发生在两处:降级经 save_layer1_from、首段摘要经 append_summary——
    归一本身是每轮幂等的内存投影,不产生任何 DB 写。"""
    cid = "92"
    ctx_store = RecordingStore()
    ctx_store.seed(cid, [
        ContextRow(1, "user", "在吗"), ContextRow(2, "assistant", "在的"),
    ])
    graph, _store = _chitchat_graph(_settings(), ctx_store=ctx_store)
    config = _config(Toolkit([], None, None), cid=cid)
    await graph.aupdate_state(config, {"messages": [
        HumanMessage("在吗"), AIMessage("在的"),
    ]})

    result = await graph.ainvoke(_input("随便聊聊"), config)

    assert result["ctx_meta"]["demoted"] is False
    assert ctx_store.saved == []                            # 未写降级锚点
    assert result["ctx_meta"]["summary_upto"] == 0          # 装配视角 = 归一后的 0
    snap = await ctx_store.load_context(cid)                # 库侧视角:仍双 NULL
    assert (snap.summary_upto, snap.layer1_from) == (None, None)


# ── 绑定测试 3:绝不向图抛异常 ────────────────────────────────────────

async def test_assemble_node_never_raises(caplog):
    """store 读炸:图照常走完,ctx_summary="" / ctx_meta={} 空值退化;model_history 退化为
    checkpoint 全量历史(C2:agent 与本轮问题同源,给 [] 等于丢问题;该轮 Human 即尾条)。"""
    graph, _ = _chitchat_graph(_settings(), ctx_store=ExplodingStore())
    config = _config(Toolkit([], None, None), cid="66")

    with caplog.at_level(logging.WARNING, logger="app.graph.nodes.context"):
        result = await graph.ainvoke(_input("在吗,随便聊聊"), config)

    assert result["reply_text"] == CHITCHAT_REPLY          # 本轮回复无恙
    assert result["ctx_summary"] == ""
    assert [m.content for m in result["model_history"]] == ["在吗,随便聊聊"]
    assert result["ctx_meta"] == {}
    assert caplog.records                                  # 退化有留痕


async def test_assemble_node_never_raises_business_route_keeps_question(caplog):
    """C2 回归(终审):业务路 store 读炸 → 退化值仍是 checkpoint 全量历史(Human 尾条
    殿后),不是 [] —— agent 拼 prompt 时问题不丢。

    修复前异常路径返回 model_history=[],agent 拿不到本轮 Human(不再单独重建),
    真发给模型的只有 [System]——业务路「用户问了什么」整个丢失。"""
    intent_model = ScriptedChatModel(scripted=[
        AIMessage(content='{"intent": "物流", "confidence": 0.9}')])
    agent_model = ScriptedChatModel(scripted=[AIMessage(content="已发货,请查收~")])
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(), store=store,
                        checkpointer=InMemorySaver(), intent_llm=intent_model,
                        ctx_store=ExplodingStore())
    config = _config(Toolkit([], None, None), cid="67")

    with caplog.at_level(logging.WARNING, logger="app.graph.nodes.context"):
        result = await graph.ainvoke(_input("订单 1001 到哪了"), config)

    # 本轮照常走完:agent 收敛落库(log_turn 落 user + assistant 终稿)
    assert [m.content for m in await store.get_history("67")] == [
        "订单 1001 到哪了", "已发货,请查收~"]
    assert [m.content for m in result["model_history"]] == ["订单 1001 到哪了"]
    # 真发给模型的输入仍含用户问题(不是裸 [System])
    seen = agent_model.seen[0]
    assert [type(m).__name__ for m in seen] == ["SystemMessage", "HumanMessage"]
    assert seen[-1].content == "订单 1001 到哪了"
    assert caplog.records


# ── 绑定测试 4:服务层重灌不截断 ──────────────────────────────────────

async def test_graph_service_seed_is_untrimmed():
    """重启形态(store 有超 3000 token 历史、checkpointer 空):种子 = 完整历史,
    不再 3000 截断(裁剪归 assemble_ctx 分层,checkpoint = 事实源全量)。"""
    from app.services.graph_service import GraphChatService

    intent_model = ScriptedChatModel(scripted=[
        AIMessage(content='{"intent": "物流", "confidence": 0.9}')])
    agent_model = ScriptedChatModel(scripted=[AIMessage(content="您的订单已发货~")])
    store = InMemorySessionStore()
    graph = build_graph(llm=agent_model, settings=_settings(), store=store,
                        checkpointer=InMemorySaver(), intent_llm=intent_model)
    async def _empty_toolkit(cid, msg):
        return Toolkit([], None, None)

    service = GraphChatService(graph, store, _settings(), _empty_toolkit)

    seed: list = []
    for i in range(20):
        seed += [HumanMessage(content=f"第{i}轮用户问:{_long_text(str(i))}"),
                 AIMessage(content=f"第{i}轮客服答:{_long_text(str(i))}")]
    assert count_tokens("".join(m.text for m in seed)) > 3000   # 确超旧 trim 预算
    await store.append("88", seed)

    [ev async for ev in service.stream_reply("88", "现在物流到哪了")]

    history = await store.get_history("88")
    assert history[0].content.startswith("第0轮")
    assert history[-1].content == "您的订单已发货~"
    # 图内状态 = 完整 42 条(20 轮 + 本轮一问一答),与 store 历史等长——
    # 截断若还在场,种子先行缩水,checkpoint 消息必然少于 store 全量
    state = (await graph.aget_state({"configurable": {"thread_id": "88"}})).values
    assert len(state["messages"]) == 42
    assert len(history) == len(state["messages"])
    # 组装产物同样吃到全量:40 条种子 + 本轮 Human(层 1/在途原文直通)
    assert len(state["model_history"]) == 41
    assert state["model_history"][0].content.startswith("第0轮")
