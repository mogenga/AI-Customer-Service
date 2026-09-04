from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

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
