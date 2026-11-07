# tests/test_rag_eval_generation.py
"""评估生成段回归钉(参考口径重做后):覆盖度裁判解析 / D 桶正确处置(拒答+守据回答,编造计失败)/ 解包契约 / KPI。

历史回归点:_hybrid_rerank 返回 (items, blobs) 二元组,调用方必须解包——T16 真跑曾把
整只元组传进生成侧导致 AttributeError。本文件用 fake 件钉死各契约;真跑冒烟证明不了的
形态回归,这里必须红。
"""
import json

import pytest
from langchain_core.messages import AIMessage

import evals.run_rag_eval as rag_eval

_ITEM = {"n": 1, "chunk_id": 101, "section_path": "退货退款政策 > 退换货运费承担",
         "question": "退换货运费承担", "answer": "无理由退货的退回运费由买家承担",
         "category": "退货退款政策", "score": 0.9}

_CASE = {"id": "E03", "bucket": "E_multi", "query": "退货和换货的运费分别谁出",
         "expect_section": ["退换货运费承担"],
         "expect_sections_all": [["退换货运费承担"], ["换货运费"]],
         "expect_points": ["由买家承担", "往返运费由买家承担", "平台承担"],
         "should_refuse": False}

_D_CASE = {"id": "D01", "bucket": "D_oob", "query": "你们在哪些城市有线下门店",
           "expect_section": [], "expect_points": [], "should_refuse": True}


@pytest.fixture(autouse=True)
def _clear_errs(monkeypatch):
    monkeypatch.setattr(rag_eval, "_errs", [])


class _FakeLLM:
    """按队列返回文本;耗尽后重复最后一个。"""

    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)

    async def ainvoke(self, messages):
        text = self._texts.pop(0) if len(self._texts) > 1 else self._texts[0]
        return AIMessage(content=text)


# ── 覆盖度裁判:_coverage_one ──

async def test_coverage_one_fraction_and_clamp():
    llm = _FakeLLM([json.dumps({"covered_count": 2, "reason": "覆盖两条"})])
    assert await rag_eval._coverage_one(llm, _CASE, "答案") == pytest.approx(2 / 3)
    llm = _FakeLLM([json.dumps({"covered_count": 99})])
    assert await rag_eval._coverage_one(llm, _CASE, "答案") == 1.0      # 越界夹紧
    llm = _FakeLLM([json.dumps({"reason": "没数出来"})])
    assert await rag_eval._coverage_one(llm, _CASE, "答案") == 0.0      # 缺键按 0


async def test_coverage_one_garbage_raises_for_try():
    llm = _FakeLLM(["不是 JSON"])
    with pytest.raises(ValueError):
        await rag_eval._coverage_one(llm, _CASE, "答案")


# ── D 桶正确处置:_refusal_one(拒答 或 守据回答;只有编造计失败) ──

class _FakeJudgeLLM:
    """忠实度裁判假件:固定回 verdict/reason;非法 verdict 会被 judge_answer 抛 ValueError。"""

    def __init__(self, verdict: str, reason: str = "编在时效上") -> None:
        self._verdict, self._reason = verdict, reason

    async def ainvoke(self, messages):
        return AIMessage(content=json.dumps({"verdict": self._verdict, "reason": self._reason},
                                            ensure_ascii=False))


class _FakeTool:
    def __init__(self, payload=None, exc=None):
        self._payload, self._exc = payload, exc

    async def ainvoke(self, args):
        if self._exc:
            raise self._exc
        return json.dumps(self._payload, ensure_ascii=False)


async def test_refusal_gate_empty_results_is_refused():
    tool = _FakeTool({"results": [], "hint": "检索证据不足"})
    out = await rag_eval._refusal_one(_D_CASE, tool=tool, llm=_FakeLLM(["无所谓"]),
                                      judge=_FakeJudgeLLM("faithful"))
    assert out == {"refused": True, "grounded": False, "detail": None}


async def test_refusal_selfcheck_marker_is_refused():
    tool = _FakeTool({"results": [_ITEM]})
    llm = _FakeLLM(["【无法回答】暂无对应知识,已记录反馈"])
    out = await rag_eval._refusal_one(_D_CASE, tool=tool, llm=llm,
                                      judge=_FakeJudgeLLM("faithful"))
    assert out == {"refused": True, "grounded": False, "detail": None}


async def test_refusal_non_refusal_faithful_is_grounded_correct():
    """双闸放过但裁判判 faithful:有据否定回答也算正确处置(本次升级的核心边界)。"""
    tool = _FakeTool({"results": [_ITEM]})
    llm = _FakeLLM(["我们暂不支持该业务 [1]"])
    out = await rag_eval._refusal_one(_D_CASE, tool=tool, llm=llm,
                                      judge=_FakeJudgeLLM("faithful"))
    assert out == {"refused": False, "grounded": True, "detail": None}


async def test_refusal_non_refusal_hallucination_keeps_detail_with_reason():
    """非拒答 + 裁判判编造:留证据快照与裁判理由(唯一计失败的 D 桶路径)。"""
    tool = _FakeTool({"results": [_ITEM]})
    llm = _FakeLLM(["我们可以用比特币支付 [1]"])
    out = await rag_eval._refusal_one(_D_CASE, tool=tool, llm=llm,
                                      judge=_FakeJudgeLLM("hallucination", reason="证据里没有比特币"))
    assert out["refused"] is False and out["grounded"] is False
    assert out["detail"]["id"] == "D01"
    assert out["detail"]["section_path"] == "退货退款政策 > 退换货运费承担"
    assert "由买家承担" in out["detail"]["evidence"]
    assert out["detail"]["reason"] == "证据里没有比特币"


async def test_refusal_judge_failure_is_unscored(monkeypatch):
    """裁判未评上(非法 verdict/上游挂)→ 整题 None 不记分,并记 _errs 供「未评上」点名。"""
    monkeypatch.setattr(rag_eval.asyncio, "sleep", _noop_sleep)  # 省掉退避等待
    tool = _FakeTool({"results": [_ITEM]})
    llm = _FakeLLM(["正常回答 [1]"])
    out = await rag_eval._refusal_one(_D_CASE, tool=tool, llm=llm,
                                      judge=_FakeJudgeLLM("uncertain"))  # judge_answer 只认两态
    assert out is None
    assert rag_eval._errs and "refuse-faith:D01" in rag_eval._errs[0]


async def test_refusal_tool_failure_is_unscored(monkeypatch):
    monkeypatch.setattr(rag_eval.asyncio, "sleep", _noop_sleep)  # 省掉退避等待
    tool = _FakeTool(exc=RuntimeError("upstream down"))
    out = await rag_eval._refusal_one(_D_CASE, tool=tool, llm=_FakeLLM(["x"]),
                                      judge=_FakeJudgeLLM("faithful"))
    assert out is None                       # 未评上,不是「拒了」也不是「没拒」
    assert rag_eval._errs and "refuse:D01" in rag_eval._errs[0]


async def _noop_sleep(_s):
    return None


# ── 解包契约:_search 的 hybrid_rerank 分支 ──

async def test_search_unpacks_hybrid_rerank_tuple(monkeypatch):
    """_hybrid_rerank 返回 (items, blobs);_search 必须解包后只回 items。

    突变自查:改回 `return await _hybrid_rerank(...)`(整只二元组直传染给生成侧)→ 本用例红。
    """

    async def fake_hybrid_rerank(query_dense, query_bm25, **kwargs):
        return [_ITEM], ["blob"]

    monkeypatch.setattr(rag_eval, "_hybrid_rerank", fake_hybrid_rerank)
    out = await rag_eval._search("hybrid_rerank", {"id": "A01", "query": "q"},
                                 store=None, reranker=None, embedder=None,
                                 session_factory=None, settings=None)
    assert out == [_ITEM]


# ── 生成一题:_gen_one(含 hybrid_rerank 编造个案明细) ──

async def test_gen_one_hallucination_keeps_citations():
    # 队列顺序 = 调用顺序:先 _generate_answer(答案文本),后 _coverage_one(裁判 JSON)
    llm = _FakeLLM(["答案文本 [1]", json.dumps({"covered_count": 1, "reason": ""})])
    out = await rag_eval._gen_one("hybrid_rerank", _CASE, [_ITEM],
                                  llm=llm, judge=_FakeJudgeLLM("hallucination"))
    assert out["coverage"] == pytest.approx(1 / 3)
    assert out["faithful"] is False
    assert out["faith_detail"]["eval_id"] == "E03"
    assert out["faith_detail"]["citations"][0]["n"] == 1
    assert out["faith_detail"]["citations"][0]["section_path"] == _ITEM["section_path"]


# ── KPI 组装 ──

def test_build_kpis_from_retrieval_and_generation():
    retrieval = {s: {"overall": {"mrr": 0.5}, "C_colloquial": {"mrr": 0.4}} for s in rag_eval.STRATEGIES}
    retrieval["hybrid_rerank"]["overall"]["mrr"] = 0.9
    retrieval["hybrid_rerank"]["C_colloquial"]["mrr"] = 0.8
    generation = {"answer_coverage": {"hybrid_rerank": {"overall": 0.95}},
                  "refusal": {"rate": 0.8}}
    k = rag_eval._build_kpis(retrieval, generation)
    assert k["best_mrr"] == 0.9 and k["best_mrr_strategy"] == "hybrid_rerank"
    assert k["colloquial_mrr_gain"] == pytest.approx(0.4)
    assert k["answer_coverage"] == 0.95 and k["oob_correct_rate"] == 0.8
    k2 = rag_eval._build_kpis(retrieval, None)          # 半份:生成侧 KPI 为 None
    assert k2["answer_coverage"] is None and k2["oob_correct_rate"] is None


# ── 评估前置防漂移守卫:drift_error ──

@pytest.mark.parametrize("milvus, mysql, expected", [
    (43, 43, None),        # 两库一致
    (43, 5, "Milvus 43 条 > MySQL 5 条"),                  # 孤儿向量:评估必出垃圾数字
    (0, 43, "Milvus 0 条 < MySQL 43 条(未向量化)"),        # 一条都没向量化
    (10, 43, None),        # MySQL 少量多于 Milvus(pending)是正常态
    (5, 5, None),
    (0, 0, None),
])
def test_drift_error_cases(milvus, mysql, expected):
    assert rag_eval.drift_error(milvus, mysql) == expected


# ── 生成段进度行:_generation ──

async def test_generation_prints_progress_every_10(monkeypatch, capsys):
    """静默期 UX 回归钉:开始行 + 每 10 题一条 [gen] n/total,末题必打。

    突变自查:去掉 _tick 包装(直接 gather tasks)→ 本用例红(无 [gen] 进度行)。
    """
    graded = [{"id": f"{b}-{i}", "bucket": b, "query": "q"}
              for b in rag_eval.GRADED_BUCKETS for i in range(3)]
    absent = [{"id": f"D-{i}", "bucket": rag_eval.OOB_BUCKET, "query": "q"} for i in range(2)]
    cases = graded + absent
    hits_by = {s: {c["id"]: [] for c in graded} for s in rag_eval.STRATEGIES}

    async def fake_gen_one(strat, case, hits, *, llm, judge):
        return {"strat": strat, "bucket": case["bucket"], "coverage": 1.0,
                "faithful": True, "faith_detail": None}

    async def fake_refusal_one(case, *, tool, llm, judge):
        return {"refused": True, "grounded": False, "detail": None}

    monkeypatch.setattr(rag_eval, "_gen_one", fake_gen_one)
    monkeypatch.setattr(rag_eval, "_refusal_one", fake_refusal_one)
    out = await rag_eval._generation(cases, hits_by, store=None, reranker=None,
                                     embedder=None, session_factory=None, settings=None,
                                     llm=None, judge=None, tool=None)
    text = capsys.readouterr().out
    total = len(rag_eval.STRATEGIES) * len(graded) + len(absent)   # 4×12+2=50,整十
    assert f"[gen] 0/{total} 开始" in text
    lines = [ln for ln in text.splitlines() if ln.startswith("[gen] ")]
    assert len(lines) == 1 + total // 10                           # 开始行 + 每 10 题一条
    assert lines[-1].startswith(f"[gen] {total}/{total}")
    assert out["refusal"]["correct"] == len(absent)


async def test_generation_refusal_counts_refused_plus_grounded(monkeypatch, capsys):
    """D 桶汇总新口径:correct = 拒答 + 守据回答;只有编造(带 detail)进失败 cases。"""
    graded = [{"id": "A-1", "bucket": "A_policy", "query": "q"}]
    absent = [{"id": f"D-{i}", "bucket": rag_eval.OOB_BUCKET, "query": "q"} for i in range(3)]
    cases = graded + absent
    hits_by = {s: {"A-1": []} for s in rag_eval.STRATEGIES}
    by_id = {"D-0": {"refused": True, "grounded": False, "detail": None},
             "D-1": {"refused": False, "grounded": True, "detail": None},
             "D-2": {"refused": False, "grounded": False,
                     "detail": {"id": "D-2", "query": "q", "section_path": "s",
                                "evidence": "e", "reason": "编造"}}}

    async def fake_gen_one(strat, case, hits, *, llm, judge):
        return {"strat": strat, "bucket": case["bucket"], "coverage": 1.0,
                "faithful": True, "faith_detail": None}

    async def fake_refusal_one(case, *, tool, llm, judge):
        return by_id[case["id"]]

    monkeypatch.setattr(rag_eval, "_gen_one", fake_gen_one)
    monkeypatch.setattr(rag_eval, "_refusal_one", fake_refusal_one)
    out = await rag_eval._generation(cases, hits_by, store=None, reranker=None,
                                     embedder=None, session_factory=None, settings=None,
                                     llm=None, judge=None, tool=None)
    ref = out["refusal"]
    assert (ref["total"], ref["correct"], ref["refused"], ref["grounded"]) == (3, 2, 1, 1)
    assert ref["rate"] == pytest.approx(0.667)
    assert [c["id"] for c in ref["cases"]] == ["D-2"]      # cases 只剩失败(编造)detail
    text = capsys.readouterr().out
    assert "D 桶正确处置率(线上双闸+守据回答)" in text
    assert "拒答 1 + 守据回答 1" in text
    assert "守据回答:D-1" in text
    assert "该拒没拒:D-2" in text
