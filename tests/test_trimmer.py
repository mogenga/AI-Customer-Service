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
