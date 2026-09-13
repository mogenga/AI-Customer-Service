from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.services.trimmer import trim_history


def _hist(*texts: str) -> list:
    out: list = []
    for t in texts:
        out.append(HumanMessage(content=t) if t.startswith("u") else AIMessage(content=t))
    return out


def counter(s: str) -> int:
    return len(s)


def test_keeps_everything_within_budget():
    msgs = _hist("u1a", "a2bb", "u3ccc")
    out = trim_history(msgs, budget_tokens=100, counter=counter)
    assert out == msgs


def test_drops_oldest_over_budget():
    msgs = _hist("u" + "x" * 50, "a" + "y" * 50, "u3short")
    out = trim_history(msgs, budget_tokens=10, counter=counter)
    # 最新的 2 条保底;更旧的超预算整条丢
    assert out == msgs[-2:]


def test_always_keeps_newest_two_even_if_over_budget():
    msgs = _hist("u1tiny", "a" + "z" * 100)
    out = trim_history(msgs, budget_tokens=5, counter=counter)
    assert out == msgs  # 保底 2 条,哪怕超预算


def test_system_messages_always_kept_and_not_counted():
    msgs = [SystemMessage(content="S" * 999)] + _hist("u1" + "x" * 30, "a2" + "y" * 30, "u3ok")
    out = trim_history(msgs, budget_tokens=10, counter=counter)
    assert out[0] == msgs[0]
    assert out[1:] == msgs[-2:]


def test_floor_two_counts_non_system_only():
    msgs = [SystemMessage(content="sys"), HumanMessage(content="only")]
    out = trim_history(msgs, budget_tokens=0, counter=counter)
    assert out == msgs


def test_empty_history():
    assert trim_history([], budget_tokens=100, counter=counter) == []


def test_budget_applies_to_history_plus_current_input():
    # 当前输入(列表最后一条)永不被裁掉
    msgs = _hist("u" + "old" * 40, "a" + "old" * 40, "ucurrent")
    out = trim_history(msgs, budget_tokens=8, counter=counter)
    assert out[-1] == msgs[-1]


def test_system_tokens_do_not_consume_budget():
    # system≈999 tokens alone; budget=100 only works if system is uncounted
    msgs = [SystemMessage(content="S" * 999)] + _hist("u" + "x" * 29, "a" + "y" * 29, "u" + "z" * 29)
    out = trim_history(msgs, budget_tokens=100, counter=counter)
    assert out[0] == msgs[0] and len(out) == 4  # all 3 non-system kept


def test_drops_all_messages_past_break_point_even_if_tiny():
    # newest 2 (10+10=20) fit; the 50 doesn't -> break; the 1-token message after it is dropped too.
    # budget=21 makes this discriminative: under skip-and-continue the 1-token msg (20+1=21<=21) would be kept.
    msgs = _hist("u", "a" + "y" * 49, "u" + "p" * 9, "a" + "q" * 9)
    out = trim_history(msgs, budget_tokens=21, counter=counter)
    assert out == msgs[-2:]


def _huge(n=200):
    return HumanMessage(content="字" * n)


# ── ch02:组感知 ──

def test_tool_group_kept_whole_when_budget_tight():
    group = [AIMessage(content="", tool_calls=[{"id": "c1", "name": "t", "args": {}}]),
             ToolMessage(content="结果", tool_call_id="c1")]
    msgs = [_huge(), group[0], group[1]]
    out = trim_history(msgs, budget_tokens=10, counter=counter)
    # 组不可拆:要么全在,要么全不在——这里保底兜住最新组
    assert group[0] in out and group[1] in out


def test_tool_group_dropped_whole_when_out_of_budget():
    group = [AIMessage(content="", tool_calls=[{"id": "c1", "name": "t", "args": {}}]),
             ToolMessage(content="结果", tool_call_id="c1")]
    msgs = [group[0], group[1], _huge(), HumanMessage("最新1"), AIMessage("最新2"), HumanMessage("最新3")]
    out = trim_history(msgs, budget_tokens=10, counter=counter)
    assert group[0] not in out and group[1] not in out   # 整组丢,不留孤儿 ToolMessage


def test_floor_is_group_aware():
    # 保底口径 = 最新 2 条消息,但按组扩展:最新 2 条里含某组的成员 → 整组保留
    group = [AIMessage(content="", tool_calls=[{"id": "c1", "name": "t", "args": {}}]),
             ToolMessage(content="结果", tool_call_id="c1")]
    msgs = [_huge(), _huge(), *group]
    out = trim_history(msgs, budget_tokens=0, counter=counter)
    assert out == group   # 预算 0:最新 2 条消息正是这一组,整组保住,更旧的丢弃


def test_group_straddling_floor_boundary_kept_whole():
    # 保底=最新 2 条消息,但最新组横跨保底边界 → 按组扩展整组保住,不裁出孤儿 ToolMessage
    group = [AIMessage(content="", tool_calls=[{"id": "c1", "name": "t", "args": {}}]),
             ToolMessage(content="结果", tool_call_id="c1")]
    msgs = [*group, HumanMessage("最新")]
    out = trim_history(msgs, budget_tokens=0, counter=counter)
    # 组内顺序不反:ToolMessage 仍跟在配对 AIMessage 之后
    assert out == [group[0], group[1], msgs[2]]
