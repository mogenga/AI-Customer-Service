# tests/test_evidence_confidence.py
"""ch09 证据置信度纯函数:加权公式边界 + 落池快照(按排名键 n 取 Top 5)。

期望值全部按 spec D10 手算;工具出参数组是首尾交错序(位置 ≠ 排名),故用 n 区分。
"""
import pytest

from app.services.evidence_confidence import (
    GATE_WEIGHTS, VALID_COUNT_CAP, VALID_SCORE_FLOOR, compute_evidence_confidence,
    snapshot_evidence,
)


def _ev(n, score, **extra):
    """一条工具出参形态的证据(含快照要丢弃的 category)。"""
    return {"n": n, "chunk_id": n * 10, "section_path": f"节 > {n}",
            "question": f"q{n}", "answer": f"a{n}", "category": "售后", "score": score, **extra}


# ── 常量:权重与有效线是设计常量,不进 Settings ──

def test_constants_pinned():
    assert (VALID_SCORE_FLOOR, VALID_COUNT_CAP, GATE_WEIGHTS) == (0.3, 3, (0.5, 0.25, 0.25))


# ── compute_evidence_confidence:四分项权重和 ──

def test_empty_evidence_scores_zero():
    assert compute_evidence_confidence([]) == (
        0.0, {"top1_score": 0.0, "valid_count": 0, "margin": 0.0, "top2_score": 0.0})


def test_single_evidence_margin_equals_top1():
    _, signals = compute_evidence_confidence([_ev(1, 0.8)])
    assert signals["top1_score"] == 0.8
    assert signals["top2_score"] == 0.0
    assert signals["margin"] == 0.8          # 单条:top2 补 0,margin = top1 自身


def test_equal_top1_top2_margin_zero():
    _, signals = compute_evidence_confidence([_ev(1, 0.8), _ev(2, 0.8)])
    assert signals["margin"] == 0.0


def test_valid_count_caps_at_three():
    score, signals = compute_evidence_confidence([_ev(n, 0.9) for n in range(1, 6)])
    assert signals["valid_count"] == 5       # 原始有效条数照实回报
    # 有效条数分项封顶:0.5*0.9 + 0.25*min(5/3,1) + 0.25*0.0
    assert score == pytest.approx(0.5 * 0.9 + 0.25 * 1.0)


def test_score_is_weighted_sum_clipped():
    # s1=2.0、margin=1.5 都越界,裁剪后 = 0.5*1 + 0.25*min(3/3,1) + 0.25*1 = 1.0
    score, signals = compute_evidence_confidence([_ev(1, 2.0), _ev(2, 0.5), _ev(3, 0.5)])
    assert score == pytest.approx(1.0)
    assert 0.0 <= score <= 1.0
    assert signals["top1_score"] == 2.0      # 信号留原始值,裁剪只发生在公式里
    assert signals["margin"] == pytest.approx(1.0)


def test_top1_top2_follow_rank_key_n():
    # 首尾交错序 [1,3,2]:按位置取会把 0.5 当 top2,按 n 取才是 0.7
    _, signals = compute_evidence_confidence([_ev(1, 0.9), _ev(3, 0.5), _ev(2, 0.7)])
    assert signals["top1_score"] == 0.9
    assert signals["top2_score"] == 0.7
    assert signals["margin"] == pytest.approx(0.2)


def test_invalid_items_and_scores_are_skipped():
    evidence = [None, "bad", {"n": 1, "score": "0.9"}, {"n": 2}, _ev(3, 0.8), _ev(4, 0.2)]
    score, signals = compute_evidence_confidence(evidence)
    assert signals["top1_score"] == 0.8
    assert signals["top2_score"] == 0.2
    assert signals["valid_count"] == 1       # 0.2 低于有效线,坏条目整条跳过
    assert score == pytest.approx(0.5 * 0.8 + 0.25 * (1 / 3) + 0.25 * 0.6)
    assert compute_evidence_confidence([None, {"n": 1, "score": "x"}])[0] == 0.0


# ── snapshot_evidence:按 n 取前 limit 条,只留六字段 ──

def test_snapshot_caps_at_limit_and_orders_by_n():
    items = [_ev(n, 1 - n / 10) for n in (1, 3, 5, 6, 4, 2)]
    snap = snapshot_evidence(items)
    assert [s["n"] for s in snap] == [1, 2, 3, 4, 5]
    assert all(set(s) == {"n", "chunk_id", "section_path", "question", "answer", "score"}
               for s in snap)                # category 等其余字段丢弃
    assert snap[0] == {"n": 1, "chunk_id": 10, "section_path": "节 > 1",
                       "question": "q1", "answer": "a1", "score": 0.9}
    assert [s["n"] for s in snapshot_evidence(items, limit=2)] == [1, 2]


def test_snapshot_empty_returns_none():
    assert snapshot_evidence([]) is None     # None → DB NULL,不是空数组
