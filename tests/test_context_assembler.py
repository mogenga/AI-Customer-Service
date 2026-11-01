# tests/test_context_assembler.py
"""context_assembler 纯函数契约:D2 三段对齐 + D4/D6 锚点切层 + assemble 本任务形态。

全假消息、无 DB、无 LLM;token 算术用注入的假计数器(len)钉成可手算整数,
另留一例走真 cl100k 口径核对默认参数接线。锚点切层按整轮粒度,工具组随轮走。
"""
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.core.tokens import count_tokens
from app.services.context_assembler import (
    KEEP_CHARS,
    TOOL_KEEP_TOKENS,
    AssembleResult,
    BandItem,
    align,
    assemble,
    slice_layers,
)
from app.services.context_budget import HistoryBudget
from app.services.context_store import ContextRow, ContextSnapshot


# ── 造数据(全假消息,无 DB)────────────────────────────────────────

def _h(t: str) -> HumanMessage:
    return HumanMessage(content=t)


def _a(t: str) -> AIMessage:
    return AIMessage(content=t)


def _tc(name: str = "query_order") -> AIMessage:
    """带工具申请的空正文 AI(D2:不落库,不属持久化种类)。"""
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": {"order_id": "1001"}, "id": "c1", "type": "tool_call"}])


def _tool(t: str = "已发货") -> ToolMessage:
    return ToolMessage(content=t, tool_call_id="c1")


def _row(msg_id: int, role: str, content: str) -> ContextRow:
    return ContextRow(msg_id=msg_id, role=role, content=content)


def _len_count(text: str) -> int:
    """假计数器:按字符数,把 token 断言钉成手算整数。"""
    return len(text)


# ── align:D2 三段对齐 ───────────────────────────────────────────────

def test_align_pairs_in_order_and_carries_ids():
    """匹配前缀:持久化种类按下标一一配对,内容取 checkpoint、id 取 DB 行;尾部 in-flight。"""
    history = [_h("q1"), _a("r1"), _h("q2"), _a("r2"), _h("q3")]
    rows = [_row(1, "user", "q1"), _row(2, "assistant", "r1"),
            _row(3, "user", "q2"), _row(4, "assistant", "r2")]
    band, in_flight = align(history, rows)
    assert [(it.msg_id, it.msg.content) for it in band] == [
        (1, "q1"), (2, "r1"), (3, "q2"), (4, "r2")]
    assert all(band[i].msg is history[i] for i in range(4))  # 原样携带 checkpoint 消息
    assert len(in_flight) == 1 and in_flight[0] is history[4]  # checkpoint 超前尾:H3 本轮


def test_align_ignores_content_drift():
    """D2 不比内容:行文本与 checkpoint 漂移(部分保存场景)照样按下标配对。"""
    history = [_h("q1"), _a("r1")]
    rows = [_row(7, "user", "崩溃后漂移的问题"), _row(9, "assistant", "漂移的回答")]
    band, in_flight = align(history, rows)
    assert [(it.msg_id, it.msg.content) for it in band] == [(7, "q1"), (9, "r1")]
    assert in_flight == []


def test_align_db_ahead_tail():
    """RR1 DB 超前尾:rows 多一对,剩余行按 role 转文本消息入带,in-flight 空。"""
    history = [_h("q1"), _a("r1")]
    rows = [_row(1, "user", "q1"), _row(2, "assistant", "r1"),
            _row(3, "user", "q2"), _row(4, "assistant", "r2")]
    band, in_flight = align(history, rows)
    assert [(it.msg_id, type(it.msg).__name__, it.msg.content) for it in band[2:]] == [
        (3, "HumanMessage", "q2"), (4, "AIMessage", "r2")]
    assert in_flight == []


def test_align_tool_messages_inherit_following_id():
    """带内非持久化(空正文 AI 申请 + ToolMessage)继承其后继持久化消息(A1)的行 id。"""
    history = [_h("q1"), _tc(), _tool(), _a("r1")]
    rows = [_row(1, "user", "q1"), _row(2, "assistant", "r1")]
    band, in_flight = align(history, rows)
    assert [(it.msg_id, it.msg.content) for it in band] == [
        (1, "q1"), (2, ""), (2, "已发货"), (2, "r1")]
    assert band[2].msg is history[2] and band[3].msg is history[3]
    assert in_flight == []


def test_align_checkpoint_ahead_inflight():
    """checkpoint 超前尾:rows 先耗尽,第一个无行可配的持久化消息起全部原样进 in-flight。"""
    history = [_h("q1"), _a("r1"), _h("q2"), _tc(), _tool()]
    rows = [_row(1, "user", "q1"), _row(2, "assistant", "r1")]
    band, in_flight = align(history, rows)
    assert [(it.msg_id, it.msg.content) for it in band] == [(1, "q1"), (2, "r1")]
    assert len(in_flight) == 3 and all(a is b for a, b in zip(in_flight, history[2:]))


def test_align_empty_rows_all_inflight():
    """空 rows(新会话/InMemory):整个 history 是 in-flight,带空。"""
    history = [_h("q1"), _a("r1"), _tc(), _tool()]
    band, in_flight = align(history, [])
    assert band == [] and in_flight == history


def test_align_trailing_tools_with_rows_left():
    """尾部工具组无后继持久化消息可继承(工具不落库,永远配不上行)→ in-flight;
    剩余行仍是 DB 超前尾,照转文本消息入带。"""
    history = [_h("q1"), _a("r1"), _tc(), _tool()]
    rows = [_row(1, "user", "q1"), _row(2, "assistant", "r1"), _row(3, "user", "q2")]
    band, in_flight = align(history, rows)
    assert [(it.msg_id, type(it.msg).__name__) for it in band] == [
        (1, "HumanMessage"), (2, "AIMessage"), (3, "HumanMessage")]
    assert in_flight == history[2:]


# ── slice_layers:锚点切层 ───────────────────────────────────────────

def test_slice_with_no_anchors_is_all_layer1():
    """任一锚点为 None → 层 2 空、全量层 1(退化但正确)。"""
    band = [BandItem(_h(f"m{i}"), i) for i in range(1, 5)]
    layer2, layer1, l2t, l1t = slice_layers(band, None, None, count=_len_count)
    assert layer2 == [] and [it.msg_id for it in layer1] == [1, 2, 3, 4]
    assert (l2t, l1t) == (0, 8)  # m1..m4 各 2 字符


def test_slice_cuts_by_anchors():
    """层 2 = (summary_upto, layer1_from] 左开右闭,层 1 = id > layer1_from。"""
    band = [BandItem(_h(f"m{i}"), i) for i in range(1, 5)]
    layer2, layer1, l2t, l1t = slice_layers(band, summary_upto=0, layer1_from=2, count=_len_count)
    assert [it.msg_id for it in layer2] == [1, 2]
    assert [it.msg_id for it in layer1] == [3, 4]
    assert (l2t, l1t) == (4, 4)
    # 两锚点相切:闭区间上界 = 下界 → 层 2 空,不重不漏
    layer2b, layer1b, _, _ = slice_layers(band, summary_upto=2, layer1_from=2, count=_len_count)
    assert layer2b == [] and [it.msg_id for it in layer1b] == [3, 4]


def test_slice_tool_follows_its_turn():
    """锚点切在整轮边界(id 2|3 之间):工具组随其轮留层 2,不拆出孤儿工具。

    工具组继承的是后继持久化消息(A1 终稿)的 id=2,所以整轮 = id {1,2},
    切在 2|3 之间;即便锚点误切在轮中(1|2),AI 申请/Tool/终稿也共享 id=2
    成组同层,永不互相拆散。
    """
    history = [_h("q1"), _tc(), _tool(), _a("r1"), _h("q2"), _a("r2")]
    rows = [_row(1, "user", "q1"), _row(2, "assistant", "r1"),
            _row(3, "user", "q2"), _row(4, "assistant", "r2")]
    band, _ = align(history, rows)
    assert [(it.msg_id, it.msg.content) for it in band] == [
        (1, "q1"), (2, ""), (2, "已发货"), (2, "r1"), (3, "q2"), (4, "r2")]
    layer2, layer1, l2t, l1t = slice_layers(band, summary_upto=0, layer1_from=2, count=_len_count)
    assert [it.msg_id for it in layer2] == [1, 2, 2, 2]
    assert isinstance(layer2[2].msg, ToolMessage)  # 工具跟同一轮的 Human/终稿同层
    assert [it.msg_id for it in layer1] == [3, 4]
    assert (l2t, l1t) == (2 + 0 + len("已发货") + 2, 2 + 2)
    # 轮中误切:工具组(id=2 三条)仍成组落在层 1,组内不散
    _, layer1_mid, _, _ = slice_layers(band, summary_upto=0, layer1_from=1, count=_len_count)
    assert [it.msg_id for it in layer1_mid] == [2, 2, 2, 3, 4]
    assert isinstance(layer1_mid[0].msg, AIMessage) and layer1_mid[0].msg.tool_calls


def test_slice_layer1_tokens_include_tool_text():
    """层 1 tokens 含带内工具消息全文(层 1 是原文,工具往返计账)。"""
    history = [_h("q1"), _tc(), _tool("abcdefgh"), _a("r1")]
    rows = [_row(1, "user", "q1"), _row(2, "assistant", "r1")]
    band, _ = align(history, rows)
    _, layer1, _, l1t = slice_layers(band, 0, 1, count=_len_count)
    assert [it.msg_id for it in layer1] == [2, 2, 2]
    assert l1t == 0 + len("abcdefgh") + len("r1")


def test_slice_default_count_is_project_counter():
    """count 默认接线 app.core.tokens.count_tokens(cl100k 唯一口径,两层都走它)。"""
    band = [BandItem(_h("你好"), 1)]
    _, _, l2t, l1t = slice_layers(band, 0, 1)
    assert l2t == count_tokens("你好") and l1t == 0
    _, _, l2t_b, l1t_b = slice_layers(band, 0, 0)
    assert l2t_b == 0 and l1t_b == count_tokens("你好")


# ── assemble:本任务形态(渲染/降级/触发留给 Task 6)─────────────────

def test_assemble_inmemory_degrade():
    """全空 snapshot(InMemory/新会话):无锚点无行 → 全量 history 原样直通 model_history。"""
    history = [_h("q1"), _a("r1"), _h("q2")]
    snap = ContextSnapshot(summary_upto=None, layer1_from=None, summary="", rows=[])
    res = assemble(history, snap, HistoryBudget(history=100, layer1=70, layer2=30))
    assert isinstance(res, AssembleResult)
    assert res.model_history == history
    assert all(a is b for a, b in zip(res.model_history, history))  # 原样:同对象
    assert res.ctx_summary == ""
    assert res.ctx_meta == {"summary_upto": None, "layer1_from": None, "layer1_tokens": 0,
                            "layer2_tokens": 0, "demoted": False, "summary_fired": False}
    assert (res.layer1_from_new, res.batch_text, res.batch_from, res.batch_upto) == (None, None, 0, 0)


def test_assemble_anchored_shape():
    """有锚点:层 2 原文占位 + 层 1 原文按序拼成 model_history;meta 带锚点与两层 tokens。"""
    history = [_h("q1"), _a("r1"), _h("q2"), _a("r2")]
    rows = [_row(1, "user", "q1"), _row(2, "assistant", "r1"),
            _row(3, "user", "q2"), _row(4, "assistant", "r2")]
    snap = ContextSnapshot(summary_upto=0, layer1_from=2, summary="梗概第一段", rows=rows)
    res = assemble(history, snap, HistoryBudget(history=100, layer1=70, layer2=30), count=_len_count)
    assert res.model_history == history  # 层 2(1,2) + 层 1(3,4) = 原 history
    assert res.ctx_summary == "梗概第一段"
    assert res.ctx_meta == {"summary_upto": 0, "layer1_from": 2, "layer1_tokens": 4,
                            "layer2_tokens": 4, "demoted": False, "summary_fired": False}


def test_assemble_appends_inflight_tail():
    """无锚点但有行:全量层 1 + in-flight 原样收尾,顺序保持、对象同一。"""
    history = [_h("q1"), _tc(), _tool(), _a("r1"), _h("q2")]
    rows = [_row(1, "user", "q1"), _row(2, "assistant", "r1")]
    snap = ContextSnapshot(summary_upto=None, layer1_from=None, summary="", rows=rows)
    res = assemble(history, snap, HistoryBudget(history=100, layer1=70, layer2=30), count=_len_count)
    assert res.model_history == history
    assert all(a is b for a, b in zip(res.model_history, history))
    assert res.ctx_meta["layer2_tokens"] == 0
    assert res.ctx_meta["layer1_tokens"] == len("q1") + 0 + len("已发货") + len("r1")  # q2 在途不计账


def test_task6_render_constants_pinned():
    """Task 6 渲染阈值常量在本模块定义,取值钉死。"""
    assert KEEP_CHARS == 60 and TOOL_KEEP_TOKENS == 100
