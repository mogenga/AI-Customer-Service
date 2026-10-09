# tests/test_rag_metrics.py
"""指标纯函数(参考口径):组级 Recall/每组倒数平均 MRR/机械要点覆盖度/拒答标记。

期望值全部手算。hits 形态 = query_faq v2 出参条目(带 section_path/question/answer)。
"""
from evals.rag_metrics import (
    coverage_mech, groups_of, hit_rank, is_refusal, mean, norm, ranks_per_group,
    recall_at, rr,
)


def _hit(sp="", q="", a=""):
    return {"section_path": sp, "question": q, "answer": a}


# ── hit_rank:只看 section_path 别名 ──

def test_hit_rank_uses_section_path_only():
    hits = [_hit(sp="商品与购物 FAQ > 运费怎么算"), _hit(sp="退货退款政策 > 退换货运费承担")]
    assert hit_rank(hits, ["退换货运费承担"]) == 2
    # 别名只出现在 question 文本里(假命中空间)不算——旧 signals 口径的修正点
    hits2 = [_hit(sp="商品与购物 FAQ > 运费怎么算", q="退换货运费承担相关")]
    assert hit_rank(hits2, ["退换货运费承担"]) == 0


def test_hit_rank_miss_is_zero():
    assert hit_rank([_hit(sp="商品规格手册 > 智能猫砂盆 Max(型号 MH-LP200)")], ["运费怎么算"]) == 0


def test_hit_rank_any_alias_wins():
    hits = [_hit(sp="退货退款政策 > 无理由退货 > 适用范围")]
    assert hit_rank(hits, ["常见问题处理时限", "适用范围"]) == 1


# ── groups_of / ranks_per_group:跨文档组 ──

def test_groups_single_and_multi():
    one = {"expect_section": ["运费怎么算"]}
    assert groups_of(one) == [["运费怎么算"]]
    two = {"expect_section": ["MH-W60"],
           "expect_sections_all": [["MH-W60"], ["MH-W40"]]}
    assert groups_of(two) == [["MH-W60"], ["MH-W40"]]
    # 组内写裸串也收编成单元素组
    loose = {"expect_section": ["a"], "expect_sections_all": ["x", ["y"]]}
    assert groups_of(loose) == [["x"], ["y"]]


def test_ranks_per_group():
    sample = {"expect_section": ["A"], "expect_sections_all": [["A"], ["B"]]}
    hits = [_hit(sp="zzz"), _hit(sp="xx > A节"), _hit(sp="xx > B节")]
    assert ranks_per_group(hits, sample) == [2, 3]


# ── recall_at:组级部分分 ──

def test_recall_at_partial_groups():
    # 两组,一组进前 5 一组没进 → 0.5
    assert recall_at([2, 9], 5) == 0.5
    assert recall_at([2, 3], 5) == 1.0
    assert recall_at([0, 0], 5) == 0.0


def test_recall_at_k_boundary():
    assert recall_at([5], 5) == 1.0     # 恰在第 k 条算进
    assert recall_at([6], 5) == 0.0     # k+1 不算


# ── rr:每组倒数平均,漏的记 0 ──

def test_rr_single_group():
    assert rr([1]) == 1.0
    assert rr([3]) == 1 / 3
    assert rr([0]) == 0.0


def test_rr_multi_group_is_mean_of_reciprocals():
    # 两块证据 @1、@3 → (1 + 1/3)/2,而不是「最后一块到位 1/3」
    assert abs(rr([1, 3]) - (1 + 1 / 3) / 2) < 1e-9
    # 一块漏 → (1 + 0)/2 = 0.5
    assert rr([1, 0]) == 0.5


# ── coverage_mech:要点子串(去空白),连续比例;无要点 None ──

def test_coverage_mech_fraction():
    hits = [_hit(q="运费怎么算", a="单笔订单满 99 元包邮,未满收取 10 元运费")]
    cov = coverage_mech(["满 99 元包邮", "10 元运费", "包邮门槛 199"], hits)
    assert abs(cov - 2 / 3) < 1e-9


def test_coverage_mech_whitespace_insensitive():
    hits = [_hit(a="建议每 2 周更换一次滤芯")]
    assert coverage_mech(["每2周"], hits) == 1.0


def test_coverage_mech_no_points_is_none():
    assert coverage_mech([], [_hit(a="x")]) is None


# ── is_refusal:标记逐字 + lstrip;空串 False ──

def test_is_refusal_marker():
    assert is_refusal("【无法回答】暂无对应知识")
    assert is_refusal("  【无法回答】前导空白也认")
    assert not is_refusal("正常回答")
    assert not is_refusal("")
    assert not is_refusal("【无法答复】变体不认")


def test_refusal_marker_byte_identity():
    # ch05 起标记唯一出处是图 agent 节点(旧 chat_service 已删),评估侧与线上逐字同源
    from app.graph.nodes.agent import _REFUSAL_MARKER
    assert _REFUSAL_MARKER == "【无法回答】"


# ── mean:None 剔除;全 None 回 0.0 ──

def test_mean_skips_none():
    assert mean([0.5, None, 1.0]) == 0.75
    assert mean([None, None]) == 0.0
    assert mean([]) == 0.0


def test_norm_strips_all_whitespace():
    assert norm(" 每 2\t周\n") == "每2周"
    assert norm(None) == ""
