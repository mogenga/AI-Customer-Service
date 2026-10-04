# tests/test_rag_metrics.py
"""指标纯函数:MRR / Recall@5 / 证据覆盖度 / 答案覆盖度 / 拒答判定。

全部手算期望值钉死(非对称形态:命中@3 而非只有命中@1);纯内存无 IO,不碰 DB/网络。
ranked_blobs 直接用裸字符串——命中判定是子串包含,与 blob 从哪个 row 拼出来无关
(chunk_blob 的拼串形态另有钉子)。
"""
from types import SimpleNamespace

import pytest

from evals.rag_metrics import (
    answer_coverage,
    bucket_evidence_coverage,
    bucket_mrr,
    bucket_recall,
    chunk_blob,
    evidence_coverage,
    first_hit_rank,
    is_refusal,
    mrr,
    oob_refusal_rate,
    recall_at_k,
)

_REFUSAL = "【无法回答】"


# ---------- MRR / first_hit_rank ----------


def test_mrr_first_hit_rank_reciprocal():
    """两题:[命中@1, 未命中] → (1/1 + 0)/2 = 0.5。"""
    cases = [
        (["甲 邮费", "乙"], ["邮费"]),
        (["丙", "丁"], ["邮费"]),
    ]
    assert mrr(cases) == pytest.approx(0.5)


def test_mrr_hit_at_rank3_and_rank1():
    """命中@3 + 命中@1 → (1/3 + 1)/2 = 2/3(倒数形态,别只测命中@1)。"""
    cases = [
        (["甲", "乙", "丙 邮费"], ["邮费"]),
        (["丁 邮费", "戊"], ["邮费"]),
    ]
    assert mrr(cases) == pytest.approx(2 / 3)


def test_mrr_no_hit_is_zero():
    """全未命中 → 0.0;空 cases → 0.0(防除零,钉死)。"""
    assert mrr([(["甲", "乙"], ["邮费"])]) == 0.0
    assert mrr([]) == 0.0


def test_first_hit_rank_one_based():
    """1-based 排名;任一 signal 子串命中即算;全不中 → 0。"""
    assert first_hit_rank(["甲", "乙 邮费"], ["邮费"]) == 2
    assert first_hit_rank(["甲 邮费"], ["邮费", "发票"]) == 1
    assert first_hit_rank(["甲", "乙"], ["邮费"]) == 0


# ---------- Recall@5 ----------


def test_recall_at5_partial_signals():
    """3 signals 命中 2 → 2/3(k=5 内,缺的那个在整个列表里都不在)。"""
    blobs = ["甲 邮费政策", "乙 包邮", "丙", "丁", "戊"]
    assert recall_at_k(blobs, ["邮费政策", "包邮", "发票"]) == pytest.approx(2 / 3)


def test_recall_at5_duplicate_hits_capped():
    """同一 signal 在多个 blob 命中 → 去重计 1,不超 1。"""
    blobs = [f"第{i}条 邮费" for i in range(5)]
    assert recall_at_k(blobs, ["邮费"]) == 1.0


def test_recall_at5_duplicate_signal_entries_deduped():
    """signals 列表本身含重复条目 → set 语义按去重后的分母算:

    unique={邮费,发票} 共 2 个,top-5 内命中 邮费 → 1/2 = 0.5。
    区分性钉子:list 语义(逐条计 2/3 ≈ 0.667)会红;set(signals) 改回
    list(signals) 的突变恰此用例倒下。
    """
    assert recall_at_k(["邮费 blob"], ["邮费", "邮费", "发票"], k=5) == pytest.approx(0.5)


def test_recall_at5_k_truncation():
    """signal 只在 rank 6 → 计 0(k=5 截断生效);放宽 k=6 才计 1。"""
    blobs = ["甲", "乙", "丙", "丁", "戊", "己 邮费"]
    assert recall_at_k(blobs, ["邮费"], k=5) == 0.0
    assert recall_at_k(blobs, ["邮费"], k=6) == 1.0


def test_recall_at5_empty_signals_defensive_zero():
    """signals 空 → 0.0(不该发生,防御)。"""
    assert recall_at_k(["甲 邮费"], []) == 0.0


def test_bucket_recall_mean_over_cases():
    """多题取均值:题一命中 2/3,题二全中 3/3 → (2/3 + 1)/2 = 5/6;空 cases → 0.0。"""
    cases = [
        (["甲 邮费", "乙 包邮"], ["邮费", "包邮", "发票"]),
        (["甲 邮费", "乙 发票 包邮"], ["邮费", "包邮", "发票"]),
    ]
    assert bucket_recall(cases, k=5) == pytest.approx(5 / 6)
    assert bucket_recall([], k=5) == 0.0


# ---------- 证据覆盖度 ----------


def test_evidence_coverage_all_signals_required():
    """单题:全部 signals 进 top-K → 1.0,缺一 → 0.0。"""
    assert evidence_coverage(["甲 邮费", "乙 退货", "丙"], ["邮费", "退货"], k=10) == 1.0
    assert evidence_coverage(["甲 邮费", "乙 退货", "丙"], ["邮费", "发货"], k=10) == 0.0


def test_evidence_coverage_k_boundary():
    """b 只在 rank 11(k=10 截断)→ 0.0;放宽 k=11 → 1.0。"""
    blobs = ["a 邮费"] + [f"填充{i}" for i in range(9)] + ["b 退货"]
    assert evidence_coverage(blobs, ["邮费", "退货"], k=10) == 0.0
    assert evidence_coverage(blobs, ["邮费", "退货"], k=11) == 1.0


def test_evidence_coverage_empty_signals_zero():
    """空 signals → 0.0(缺证据的定义,非「完美覆盖」)。"""
    assert evidence_coverage(["甲 邮费"], [], k=10) == 0.0


def test_bucket_evidence_coverage_case_ratio():
    """两题:一题全 signals 进 top-K → 占比 0.5(K=最终列表深度)。"""
    cases = [
        (["a 邮费", "b 退货"], ["邮费", "退货"]),
        (["a 邮费", "b"], ["邮费", "退货"]),
    ]
    assert bucket_evidence_coverage(cases, k=10) == pytest.approx(0.5)
    assert bucket_evidence_coverage([], k=10) == 0.0


# ---------- 桶级 MRR 包装 ----------


def test_bucket_mrr_is_mrr_alias():
    """bucket_mrr 就是 mrr 的别名:同入同出。"""
    cases = [(["甲 邮费"], ["邮费"]), (["乙"], ["邮费"])]
    assert bucket_mrr(cases) == pytest.approx(0.5)
    assert bucket_mrr([]) == 0.0


# ---------- 答案覆盖度 / 拒答率 ----------


def test_answer_coverage():
    """40 题中 35 个实质回答 → 0.875;拒答标记不算实质回答。"""
    answers = ["实质回答"] * 35 + [f"{_REFUSAL}暂无对应知识{i}" for i in range(5)]
    assert answer_coverage(answers) == pytest.approx(0.875)
    # 手造小样:4 题 3 答非拒答 → 0.75
    assert answer_coverage(["好答案", f"{_REFUSAL}缺证据", "好答案二", "好答案三"]) == pytest.approx(0.75)
    assert answer_coverage([f"{_REFUSAL}x"]) == 0.0
    assert answer_coverage([]) == 0.0
    # 前导空格的拒答同样不算实质回答(与 is_refusal 口径一致)
    assert answer_coverage([f"  {_REFUSAL}x"]) == 0.0


def test_oob_refusal_rate():
    """10 题 8 拒 → 0.8;空列表 → 0.0。"""
    answers = [f"{_REFUSAL}库外问题{i}" for i in range(8)] + ["实质回答甲", "实质回答乙"]
    assert oob_refusal_rate(answers) == pytest.approx(0.8)
    assert oob_refusal_rate([]) == 0.0


def test_is_refusal_marker():
    """前导空格容忍;变体字「【无法答复】」不认;空串 False。"""
    assert is_refusal(f"{_REFUSAL}检索未命中") is True
    assert is_refusal(f"  {_REFUSAL}检索未命中") is True
    assert is_refusal("正常回答") is False
    assert is_refusal("") is False
    assert is_refusal("【无法答复】") is False


# ---------- chunk_blob 拼串形态 ----------


def test_chunk_blob_none_section_path_has_no_none_literal():
    """section_path=None(ORM 属性)→ 该段拼空串,不出现 "None" 字样(双空格)。"""
    row = SimpleNamespace(category="退货政策", section_path=None, questions="运费怎么算")
    assert chunk_blob(row) == "退货政策  运费怎么算"


def test_chunk_blob_field_order_category_section_questions():
    """计划字段序:category + section_path + questions(ch03 先例是 category +
    questions + section_path;子串命中语义下不影响结果,形态以此钉死)。"""
    row = SimpleNamespace(category="售后手册", section_path="赔付/时效", questions="处理时限")
    assert chunk_blob(row) == "售后手册 赔付/时效 处理时限"


def test_chunk_blob_feeds_signal_match():
    """拼串端到端:questions 里的信号能被 first_hit_rank 在 blob 上找到。"""
    row = SimpleNamespace(category="退货政策", section_path=None, questions="七天无理由退货")
    assert first_hit_rank([chunk_blob(row)], ["无理由退货"]) == 1
    assert first_hit_rank([chunk_blob(row)], ["发票"]) == 0


def test_refusal_marker_matches_chat_service_constant():
    """评估口径与运行时自评闸逐字节同源(漂移必红)。"""
    from app.services.chat_service import _REFUSAL_MARKER

    assert _REFUSAL_MARKER == _REFUSAL
