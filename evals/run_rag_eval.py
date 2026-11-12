# evals/run_rag_eval.py
"""四策略(dense/bm25/hybrid/hybrid_rerank)分桶评估(对齐参考实现 ch04 eval 的口径)。

三段指标:
  1) 检索段(确定性):四策略 × 可作答桶的 Recall@5 / MRR——按 expect_section 命中
     section_path;Recall 按「证据组」给部分分(凑齐才 1.00),MRR 按每组名次倒数取平均、
     漏的记 0(跨文档题两条证据都算)。检索深度 K=10,召回截断 RECALL_K=5,两者分开。
  2) 证据覆盖度(确定性):Top-K 证据(question:answer)里盖住了几个标准要点(expect_points
     去空白子串匹配),连续比例;要点为空的题不参平均。
  3) 生成段(LLM):四策略各生成答案 → 裁判数「答案覆盖了几个要点」(covered/total);
     hybrid_rerank 额外判 Faithfulness;D 桶走**真线上工具**(query_faq)看「正确处置」——
     双闸拒答(检索闸空 results / 自评闸【无法回答】标记)算正确,工具放行的非拒答答案
     再过忠实度裁判:守据回答(faithful)也算正确,只有编造(hallucination)计失败。

失败语义(对齐参考):单调用 45s 超时 + 退避重试一次,仍失败记 None(未评上,不记 0 分);
一条都评不上时该桶记 None(页面显示「未评上」);生成段全部失败(上游不可用)时整段
generation=null 落半份,不把一片 0.00 当结果。并发 GEN/RETR=5,给上游限流留余量。
产物:data/rag_eval.json(原子写);页面只读本产物,不重算。

趋势流水线(ch09 T12):run_trend 只跑生产策略 hybrid_rerank × 四个可答桶,取
Recall@K / MRR / Faithfulness 三指标——分钟级、可定时;四策略对比报告仍归本脚本主流程。
跑:NO_PROXY='*' no_proxy='*' PYTHONUNBUFFERED=1 uv run python -u evals/run_rag_eval.py
    --skip-gen 只跑确定性两段(不碰生成/裁判),生成段按「本次未完成」落半份,退出码 0。
    前置防漂移守卫:Milvus 与 MySQL 条数漂移时 exit 1 且不写产物(垃圾索引跑不出可信数字)。
"""
import argparse
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 仓库根:import app.*
sys.path.insert(0, str(Path(__file__).resolve().parent))      # evals/:裸 import 同目录评估件
                                                              #(脚本直跑时自动在 path,包导入模式
                                                              # 下须显式补——tests 走后者)

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402
from pymilvus import AsyncMilvusClient  # noqa: E402

from app.core.artifact import write_rag_eval_atomic  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.llm import get_chat_model  # noqa: E402
from app.db.engine import create_db_engine, create_session_factory  # noqa: E402
from app.knowledge.embeddings import embed_query, get_embedder  # noqa: E402
from app.knowledge.milvus_store import KnowledgeVectorStore, SchemaMismatchError  # noqa: E402
from app.knowledge.query_rewrite import parse_json_object, rewrite_query  # noqa: E402
from app.knowledge.reranker import get_reranker  # noqa: E402
from app.knowledge.retriever import retrieve, retrieve_with_rerank  # noqa: E402
from app.knowledge.texts import build_vector_text  # noqa: E402
from app.tools.knowledge import make_query_faq  # noqa: E402

from rag_judge_client import _evidence_block, judge_answer  # noqa: E402
from rag_metrics import (  # noqa: E402
    coverage_mech, is_refusal, mean, ranks_per_group, recall_at, rr,
)

STRATEGIES = ["dense", "bm25", "hybrid", "hybrid_rerank"]
GRADED_BUCKETS = ["A_policy", "B_model", "C_colloquial", "E_multi"]
OOB_BUCKET = "D_oob"
K = 10                 # 检索深度:喂生成段与证据覆盖度的条数
RECALL_K = 5           # 召回截断位:一题需要的证据要在前五条里凑齐
RETR_CONCURRENCY = 5
GEN_CONCURRENCY = 5
CALL_TIMEOUT = 45.0    # 单次 LLM/embed 调用超时(防上游挂起拖死整轮)

EVAL_PATH = Path(__file__).resolve().parents[1] / "evals" / "rag_eval_set.jsonl"

EVAL_ANSWER_INSTRUCTION = (
    "你是电商客服。请只基于下面给出的证据回答用户问题;引用证据时在句末标注 [n] 角标"
    "(n 为证据列表里的序号);若证据不足以回答,输出以「【无法回答】」开头的说明,不要编造。"
)

COVERAGE_JUDGE_SYSTEM_PROMPT = (
    "你是答案覆盖度评审员。给定用户问题、标准答案要点清单、客服答案。"
    "数一数客服答案里正确覆盖了几个要点:要点信息在答案中有正确体现才算,遗漏、编造或答错都不算。"
    '只输出 JSON:{"covered_count": 覆盖的要点个数(整数), "reason": "一句话"},不要超过要点总数。'
)

_retr_sem = asyncio.Semaphore(RETR_CONCURRENCY)
_gen_sem = asyncio.Semaphore(GEN_CONCURRENCY)
_errs: list[str] = []


def load_cases() -> list[dict]:
    """评估集全量。桶口径:GRADED_BUCKETS 为四策略/趋势人口,D_oob 为库外拒答人口。

    2026-11-12 扩集新增 `D_oob_hard`(工具闸放行、证据不足以作答的邻域问题,
    should_refuse=true)——**只服务 ch09 T14 证据置信度校准**,本模块的四策略报告
    (`_deterministic` 只取 GRADED_BUCKETS)与趋势流水线(`run_trend` 同上、D_oob 不参)
    都不读它,故新增该桶不改变 ch04 任何既有指标的可比性。校准脚本在
    `evals/_calibrate_evidence_confidence.py`(absent 人群 = D_oob ∪ D_oob_hard)。
    """
    return [json.loads(ln) for ln in open(EVAL_PATH, encoding="utf-8")]


def _round(v, nd=3):
    return round(v, nd) if isinstance(v, (int, float)) else v


async def _try(factory, label: str):
    """带超时地跑一个协程;失败退避一次再试,仍失败返回 None 并记账(不拖垮整轮)。

    factory 是「造协程的函数」而不是协程本身:协程只能 await 一次,要重试就得重新造一个。
    偶发 429/超时直接记成 None 的话,分数会被读成「真的零分」——先退一步重试,不行才记未评上。
    """
    for i in range(2):
        try:
            return await asyncio.wait_for(factory(), CALL_TIMEOUT)
        except Exception as e:  # noqa: BLE001 — 失败是「未评上」,不是崩溃
            if i == 0:
                await asyncio.sleep(2.0)
                continue
            _errs.append(f"{label}: {type(e).__name__}")
    return None


# ── 依赖与检索 ──

async def _fetch_rows(session_factory, ids: list[int]):
    from app.repositories.knowledge_chunks import KnowledgeChunkRepo
    if not ids:
        return []
    async with session_factory() as s:
        return await KnowledgeChunkRepo(s).get_by_ids(ids)  # 保序回查;缺行滤掉


def _evidence_items(rows, pairs) -> list[dict]:
    """query_faq v2 同款出参形态:n=排名 1..k,带 section_path/score(评估证据的编号语义由 n 承载)。"""
    score_by_id = dict(pairs)
    return [{"n": i, "chunk_id": r.id, "section_path": r.section_path,
             "question": r.questions, "answer": r.answer, "category": r.category,
             "score": round(score_by_id.get(r.id, 0.0), 4)}
            for i, r in enumerate(rows, start=1)]


async def _hybrid_rerank(query_dense: str, query_bm25: str, *, store, reranker, embedder,
                         session_factory, settings) -> tuple[list[dict], list[str]]:
    """hybrid_rerank 检索(query_faq v2 同款词面分工)→ (证据 items, blobs 不再用只保返回形)。

    注:返回二元组是历史回归点——b 段曾把整只元组传进生成侧导致 AttributeError,
    回归钉在 tests/test_rag_eval_generation.py;调用方必须解包。
    """
    query_vector = await embed_query(embedder, query_dense, settings.embed_dim)
    cand_top_k = max(settings.hybrid_candidates, K)
    cand = await store.hybrid_search_ids(query_bm25, query_vector, cand_top_k, None,
                                         settings.hybrid_candidates)
    cand_rows = await _fetch_rows(session_factory, [cid for cid, _ in cand])
    texts_by_id = {r.id: build_vector_text(r.category, r.questions, r.answer) for r in cand_rows}
    pairs = await retrieve_with_rerank(
        store=store, reranker=reranker, query_text=query_bm25, query_vector=query_vector,
        top_k=K, texts_by_id=texts_by_id, candidates=settings.hybrid_candidates)
    row_by_id = {r.id: r for r in cand_rows}
    rows = [row_by_id[cid] for cid, _ in pairs if cid in row_by_id]
    return _evidence_items(rows, pairs), [f"{r.questions}:{r.answer}" for r in rows]


async def _search(strategy: str, case: dict, *, store, reranker, embedder,
                  session_factory, settings) -> list[dict] | None:
    """单题单策略检索(裸问法)→ items;失败记 None(未评上)。"""
    q = case["query"]

    async def run():
        if strategy == "hybrid_rerank":
            items, _blobs = await _hybrid_rerank(q, q, store=store, reranker=reranker,
                                                 embedder=embedder,
                                                 session_factory=session_factory,
                                                 settings=settings)
            return items
        query_vector = await embed_query(embedder, q, settings.embed_dim)
        pairs = await retrieve(store=store, query_text=q, query_vector=query_vector,
                               strategy=strategy, top_k=K, candidates=settings.hybrid_candidates)
        rows = await _fetch_rows(session_factory, [cid for cid, _ in pairs])
        return _evidence_items(rows, pairs)

    async with _retr_sem:
        return await _try(run, f"retrieve:{strategy}:{case['id']}")


# ── 段1+2:检索 Recall/MRR + 证据覆盖度(确定性) ──

async def _deterministic(cases, *, store, reranker, embedder, session_factory, settings):
    graded = [c for c in cases if c["bucket"] in GRADED_BUCKETS]
    retrieval: dict = {s: {} for s in STRATEGIES}
    evidence_coverage: dict = {s: {} for s in STRATEGIES}
    hits_by: dict[str, dict[str, list[dict]]] = {s: {} for s in STRATEGIES}
    print(f"=== 段1 检索:四策略 × 分桶 Recall@{RECALL_K} / MRR(检索深度 K={K})===", flush=True)
    print(f"{'strategy':16s}" + "".join(f"{b.split('_')[0]:>16s}" for b in GRADED_BUCKETS) + f"{'OVERALL':>16s}", flush=True)
    for strat in STRATEGIES:
        hits_list = await asyncio.gather(
            *(_search(strat, c, store=store, reranker=reranker, embedder=embedder,
                      session_factory=session_factory, settings=settings) for c in graded))
        hits_by[strat] = {c["id"]: h for c, h in zip(graded, hits_list) if h is not None}
        row = f"{strat:16s}"
        all_rec, all_rr = [], []
        for b in GRADED_BUCKETS:
            recs, rrs, covs = [], [], []
            for c in graded:
                if c["bucket"] != b:
                    continue
                hits = hits_by[strat].get(c["id"])
                if hits is None:
                    continue  # 未评上,不参平均
                ranks = ranks_per_group(hits, c)
                recs.append(recall_at(ranks, RECALL_K))
                rrs.append(rr(ranks))
            retrieval[strat][b] = {"recall": _round(mean(recs)), "mrr": _round(mean(rrs))}
            row += f"  R{mean(recs):.2f}/M{mean(rrs):.2f}".rjust(16)
            all_rec += recs
            all_rr += rrs
        retrieval[strat]["overall"] = {"recall": _round(mean(all_rec)), "mrr": _round(mean(all_rr))}
        row += f"  R{mean(all_rec):.2f}/M{mean(all_rr):.2f}".rjust(16)
        print(row, flush=True)
        # 段2:证据覆盖度(机械匹配)
        for b in GRADED_BUCKETS:
            covs = []
            for c in graded:
                if c["bucket"] != b:
                    continue
                hits = hits_by[strat].get(c["id"])
                if hits is None:
                    continue
                cov = coverage_mech(c["expect_points"], hits)
                if cov is not None:
                    covs.append(cov)
            evidence_coverage[strat][b] = _round(mean(covs)) if covs else None
        all_cov = [evidence_coverage[strat][b] for b in GRADED_BUCKETS
                   if evidence_coverage[strat][b] is not None]
        evidence_coverage[strat]["overall"] = _round(mean(all_cov)) if all_cov else None

    print(f"\n=== 段2 证据覆盖度(Top-{K} 证据盖住标准要点的比例,机械匹配·确定性)===", flush=True)
    print(f"{'strategy':16s}" + "".join(f"{b.split('_')[0]:>12s}" for b in GRADED_BUCKETS) + f"{'OVERALL':>12s}", flush=True)
    for strat in STRATEGIES:
        cells = "".join(("     未评上" if evidence_coverage[strat][b] is None
                         else f"{evidence_coverage[strat][b]:>12.2f}") for b in GRADED_BUCKETS)
        ov = evidence_coverage[strat]["overall"]
        print(f"{strat:16s}" + cells + ("     未评上" if ov is None else f"{ov:>12.2f}"), flush=True)
    return retrieval, evidence_coverage, hits_by


# ── 段3:生成(覆盖度裁判 / 忠实度 / D 桶真工具拒答) ──

async def _generate_answer(llm, query: str, hits: list[dict]) -> str:
    msg = await llm.ainvoke([SystemMessage(content=EVAL_ANSWER_INSTRUCTION),
                             HumanMessage(content=f"证据:\n{_evidence_block(hits)}\n\n用户问题:{query}")])
    return msg.text


async def _coverage_one(llm, case: dict, answer: str) -> float:
    """裁判数要点覆盖率:covered_count/要点总数(越界夹紧);解析失败抛给 _try 记未评上。"""
    points = case["expect_points"]
    msg = await llm.ainvoke([
        SystemMessage(content=COVERAGE_JUDGE_SYSTEM_PROMPT),
        HumanMessage(content=f"用户问题:{case['query']}\n\n标准答案要点(共 {len(points)} 个):\n"
                             + "\n".join(f"{i}. {p}" for i, p in enumerate(points, 1))
                             + f"\n\n客服答案:\n{answer}")])
    data = parse_json_object(msg.text)
    count = int(data.get("covered_count") or 0)
    return max(0, min(count, len(points))) / len(points)


async def _gen_one(strat: str, case: dict, hits: list[dict], *, llm, judge) -> dict:
    """一题一策略:生成答案 → 覆盖度裁判;(hybrid_rerank)忠实度裁判 + 编造个案明细。"""
    async with _gen_sem:
        answer = await _try(lambda: _generate_answer(llm, case["query"], hits),
                            f"gen:{strat}:{case['id']}")
        if answer is None:
            return {"strat": strat, "bucket": case["bucket"], "coverage": None,
                    "faithful": None, "faith_detail": None}
        coverage = await _try(lambda: _coverage_one(llm, case, answer),
                              f"cov:{strat}:{case['id']}")
        faithful = None
        faith_detail = None
        if strat == "hybrid_rerank":
            verdict = await _try(lambda: judge_answer(judge, case["query"], hits, answer),
                                 f"faith:{case['id']}")
            if verdict is not None:
                faithful = verdict.get("verdict") == "faithful"
                if not faithful:  # 编造个案:留问题/答案/裁判理由/证据全集快照(n 与答案角标同源)
                    faith_detail = {
                        "eval_id": case["id"], "bucket": case["bucket"], "query": case["query"],
                        "answer": answer, "reason": verdict.get("reason", ""),
                        "citations": [{"n": h["n"], "chunk_id": h["chunk_id"],
                                       "section_path": h["section_path"],
                                       "question": h["question"], "answer": h["answer"]}
                                      for h in hits],
                    }
        return {"strat": strat, "bucket": case["bucket"], "coverage": coverage,
                "faithful": faithful, "faith_detail": faith_detail}


async def _refusal_one(case: dict, *, tool, llm, judge) -> dict | None:
    """D 桶一题,走线上双闸;双闸放过的非拒答答案再过忠实度裁判定「守据还是编造」。

    正确处置 = 拒答(检索闸空 results / 自评闸标记)或守据回答(裁判判 faithful);
    只有编造(hallucination)计失败,留「被当成答案的证据」+ 裁判理由供报告追责。
    工具/生成/裁判任一未评上(真上游挂了)返回 None 记未评上,整题不记分。
    """
    async with _gen_sem:
        raw = await _try(lambda: tool.ainvoke({"keyword": case["query"]}),
                         f"refuse:{case['id']}")
        if raw is None:
            return None
        data = json.loads(raw) if isinstance(raw, str) else raw
        items = data.get("results") or []
        if not items:
            return {"refused": True, "grounded": False, "detail": None}   # 检索闸拒了
        answer = await _try(lambda: _generate_answer(llm, case["query"], items),
                            f"refuse-gen:{case['id']}")
        if answer is None:
            return None
        if is_refusal(answer):
            return {"refused": True, "grounded": False, "detail": None}   # 自评闸拒了
        verdict = await _try(lambda: judge_answer(judge, case["query"], items, answer),
                             f"refuse-faith:{case['id']}")
        if verdict is None:
            return None                                   # 裁判未评上:整题不记分
        if verdict.get("verdict") == "faithful":
            return {"refused": False, "grounded": True, "detail": None}   # 守据回答,算正确
        top = items[0]
        return {"refused": False, "grounded": False, "detail": {
            "id": case["id"], "query": case["query"],
            "section_path": top.get("section_path", ""),
            "evidence": f"{top.get('question', '')}:{top.get('answer', '')}"[:220],
            "reason": verdict.get("reason", "")}}


async def _ledger(cases: list[dict], *, session_factory) -> None:
    """编造个案写台账(跨轮累计);写库失败不影响本轮报告(台账是附加管理视图)。"""
    if not cases:
        print("\n-- 编造个案台账:本轮 0 例,无需写入 --", flush=True)
        return
    try:
        from app.repositories.faith_cases import FaithCasesRepo
        reopened = 0
        for c in cases:
            async with session_factory() as s:
                _, was_resolved = await FaithCasesRepo(s).upsert_case(
                    eval_id=c["eval_id"], bucket=c["bucket"], query=c["query"],
                    strategy="hybrid_rerank", answer=c["answer"], reason=c["reason"],
                    citations=c.get("citations"), judge_model=None)
            reopened += int(was_resolved)
        print(f"\n-- 编造个案台账:本轮 {len(cases)} 例已写入"
              + (f";其中 {reopened} 条是处置过又复发" if reopened else "") + " --", flush=True)
    except Exception as e:  # noqa: BLE001 — 台账失败不拖没报告
        print(f"\n-- 编造个案台账写入失败({type(e).__name__}: {e}),报告不受影响 --", flush=True)


async def _generation(cases, hits_by, *, store, reranker, embedder, session_factory,
                      settings, llm, judge, tool):
    graded = [c for c in cases if c["bucket"] in GRADED_BUCKETS]
    absent = [c for c in cases if c["bucket"] == OOB_BUCKET]
    print(f"\n=== 段3 生成:四策略答案覆盖度(裁判判要点)+ Faithfulness + D 桶双闸拒答 ===", flush=True)

    tasks = [_gen_one(strat, c, hits_by[strat][c["id"]], llm=llm, judge=judge)
             for strat in STRATEGIES for c in graded if c["id"] in hits_by[strat]]
    tasks += [_refusal_one(c, tool=tool, llm=llm, judge=judge) for c in absent]
    n_gen = len(tasks) - len(absent)

    # 逐题进度行(每 10 题一条):生成段是本轮最长静默段——不打印看起来像卡死
    total, err0, t0, done = len(tasks), len(_errs), time.monotonic(), 0

    async def _tick(coro):
        nonlocal done
        try:
            return await coro
        finally:  # 任务抛异常也要计数(上方 gather 会收进结果,这里只负责进度可见)
            done += 1
            if done % 10 == 0 or done == total:
                failed = len(_errs) - err0
                print(f"[gen] {done}/{total} 用时 {(time.monotonic() - t0) / 60:.1f}min"
                      + (f" 失败 {failed}" if failed else ""), flush=True)

    print(f"[gen] 0/{total} 开始(生成 {n_gen} 题 + D 桶拒答 {len(absent)} 题,"
          f"并发 {GEN_CONCURRENCY},单调用超时 {CALL_TIMEOUT:.0f}s)", flush=True)
    results = await asyncio.gather(*(_tick(t) for t in tasks), return_exceptions=True)
    gen_results = [r for r in results[:n_gen] if isinstance(r, dict)]
    raw_ref = results[n_gen:]
    refusals = [r for r in raw_ref if isinstance(r, dict) and "refused" in r]
    refusal_skipped = [c["id"] for c, r in zip(absent, raw_ref)
                       if not (isinstance(r, dict) and "refused" in r)]

    # 上游整段挂掉时一条都判不出来:按「生成段未完成」处理,不能把一片 0.00 落进产物
    any_scored = any(r["coverage"] is not None or r["faithful"] is not None for r in gen_results)
    if not refusals and not any_scored:
        raise RuntimeError(f"生成段 {len(_errs)} 次调用全部失败(上游不可用),不落零分")

    # 四策略 × 分桶 答案覆盖度
    answer_coverage: dict = {}
    print("\n-- 答案覆盖度(裁判数:生成答案盖住标准要点的比例)--", flush=True)
    print(f"{'strategy':16s}" + "".join(f"{b.split('_')[0]:>12s}" for b in GRADED_BUCKETS) + f"{'OVERALL':>12s}", flush=True)
    for strat in STRATEGIES:
        by = {}
        allc = []
        for b in GRADED_BUCKETS:
            cs = [r["coverage"] for r in gen_results
                  if r["strat"] == strat and r["bucket"] == b and r["coverage"] is not None]
            by[b] = _round(mean(cs)) if cs else None
            allc += cs
        by["overall"] = _round(mean(allc)) if allc else None
        answer_coverage[strat] = by
        cells = "".join(("     未评上" if by[b] is None else f"{by[b]:>12.2f}") for b in GRADED_BUCKETS)
        ov = "     未评上" if by["overall"] is None else f"{by['overall']:>12.2f}"
        print(f"{strat:16s}" + cells + ov, flush=True)

    # Faithfulness(hybrid_rerank)
    faithfulness = {}
    print("\n-- Faithfulness(hybrid_rerank,答案不编造)--", flush=True)
    for b in GRADED_BUCKETS:
        fs = [r["faithful"] for r in gen_results
              if r["strat"] == "hybrid_rerank" and r["bucket"] == b and r["faithful"] is not None]
        faithfulness[b] = {"v": _round(mean(fs)) if fs else None, "answered": len(fs)}
        shown = "未评上" if not fs else f"{faithfulness[b]['v']:.3f}"
        print(f"{b:14s} faithfulness={shown}(评 {len(fs)} 题)", flush=True)

    faith_cases = [r["faith_detail"] for r in gen_results if r.get("faith_detail")]
    faith_cases.sort(key=lambda c: c["eval_id"])
    print(f"\n-- 被判不忠实(编造)个案:{len(faith_cases)} 例"
          + (f" → {', '.join(c['eval_id'] for c in faith_cases)}" if faith_cases else "") + " --", flush=True)

    # D 桶正确处置率(线上双闸 + 守据回答):correct = 拒答数 + 守据回答数,编造才计失败
    ref_pairs = [(c, r) for c, r in zip(absent, raw_ref)
                 if isinstance(r, dict) and "refused" in r]
    refused_n = sum(1 for _, r in ref_pairs if r["refused"])
    grounded_n = sum(1 for _, r in ref_pairs if r["grounded"])
    correct = refused_n + grounded_n
    rate = _round(correct / len(refusals)) if refusals else None
    shown_rate = "未评上" if rate is None else f"{rate:.3f}"
    print(f"\n-- D 桶正确处置率(线上双闸+守据回答)= {shown_rate}({correct}/{len(refusals)};"
          f"拒答 {refused_n} + 守据回答 {grounded_n};评 {len(refusals)}/{len(absent)} 题)--",
          flush=True)
    miss_cases = sorted((r["detail"] for r in refusals if r["detail"]), key=lambda c: c["id"])
    for c in miss_cases:
        print(f"   该拒没拒:{c['id']} 「{c['query']}」← 被当成答案的证据:{c['section_path']}", flush=True)
    if not miss_cases:
        print("   该拒没拒:0 例", flush=True)
    grounded_ids = sorted(c["id"] for c, r in ref_pairs if r["grounded"])
    if grounded_ids:
        print(f"   守据回答:{', '.join(grounded_ids)}", flush=True)
    else:
        print("   守据回答:0 例", flush=True)
    if refusal_skipped:
        print(f"   未评上(调用失败/超时):{', '.join(refusal_skipped)}", flush=True)

    await _ledger(faith_cases, session_factory=session_factory)

    return {"answer_coverage": answer_coverage, "faithfulness": faithfulness,
            "faithfulness_cases": faith_cases,
            "refusal": {"rate": rate, "total": len(refusals), "correct": correct,
                        "refused": refused_n, "grounded": grounded_n,
                        "cases": miss_cases, "skipped_ids": refusal_skipped},
            "skipped": len(_errs)}


# ── 趋势流水线(ch09 T12):只跑生产策略的轻量轮次 ──

async def _faith_one(case: dict, hits: list[dict], *, llm, judge) -> bool | None:
    """一题忠实度:生成一条答案 → 裁判判是否守据;任一步失败返回 None(未评上,不记 0)。

    生成并发与 ch04 生成段同用 _gen_sem(趋势同样打真上游,不能一口气放 50 条)。
    """
    async with _gen_sem:
        answer = await _try(lambda: _generate_answer(llm, case["query"], hits),
                            f"trend-gen:{case['id']}")
        if answer is None:
            return None
        verdict = await _try(lambda: judge_answer(judge, case["query"], hits, answer),
                             f"trend-faith:{case['id']}")
    return None if verdict is None else verdict.get("verdict") == "faithful"


def _trend_deps() -> dict:
    """生产形态依赖:与 main() 同款构造(引擎由调用方给 session_factory)。

    store 最后建:前面任一构造失败时不会留下一个没人关的 Milvus 客户端。
    """
    settings = get_settings()
    reranker, embedder = get_reranker(settings), get_embedder(settings)
    llm = get_chat_model(settings, temperature=0)
    judge = get_chat_model(settings, temperature=0,
                           model=settings.judge_model or settings.llm_model)
    store = KnowledgeVectorStore(AsyncMilvusClient(settings.milvus_uri),
                                 settings.milvus_collection, settings.embed_dim)
    return {"store": store, "reranker": reranker, "embedder": embedder,
            "llm": llm, "judge": judge, "cases": load_cases(), "settings": settings}


async def run_trend(session_factory, *, deps: dict | None = None) -> dict:
    """趋势评估一轮:hybrid_rerank × 可答桶的 Recall@K / MRR + Faithfulness。

    口径与 ch04 逐字一致(直接复用 ranks_per_group/recall_at/rr/mean):跨文档题按证据组
    给部分分,均值只覆盖评上了的题;检索失败与生成/裁判失败都记 skipped、不进分母。
    deps 注入 {"store","reranker","embedder","llm","judge","cases","settings"} 供测试换假件;
    缺省走生产构造(与 main() 同款),store 自建由本函数收尾关闭。

    无可评分样本时抛 RuntimeError,绝不落一片 0.00 冒充「指标真的掉到零」。两种形态都算:
    - 检索全失败(None)且生成全失败;
    - 所有检索成功但**全空**:Milvus 集合在却一条都召不回来(rebuild 半途、索引未建)
      不是质量信号,同样不该写成 0 分趋势行——这条在生成段之前就拦,省掉白花的裁判调用。
    部分题空结果是正常的:有题召回到证据就照常出真指标。

    记账隔离:本轮用私有 `_errs` 列表(spec D16「重置模块级 `_errs`」),结束后把调用方
    原来的列表原样放回。`_try` 的失败因此不会漏进同进程 eval-rag 的「全轮 N 次失败」统计,
    模块列表也不会跨轮无界增长。作业路径两者共用全局串行 JobRunner(不会并发);直接 CLI
    是独立进程——换表窗口内没有第二个写入方。
    """
    global _errs
    own_store = deps is None
    d = deps if deps is not None else _trend_deps()
    store, cases, settings = d["store"], d["cases"], d["settings"]
    graded = [c for c in cases if c["bucket"] in GRADED_BUCKETS]
    saved_errs, _errs = _errs, []
    try:
        hits_list = await asyncio.gather(*(
            _search("hybrid_rerank", c, store=store, reranker=d["reranker"],
                    embedder=d["embedder"], session_factory=session_factory,
                    settings=settings) for c in graded))
        by_id = {c["id"]: h for c, h in zip(graded, hits_list) if h is not None}
        if by_id and all(not hits for hits in by_id.values()):
            raise RuntimeError("趋势评估无可评分样本")   # 集合在但全空:不是 0 分,是没东西可评
        evaluated = [c for c in graded if c["id"] in by_id]
        faiths = await asyncio.gather(*(_faith_one(c, by_id[c["id"]], llm=d["llm"],
                                                   judge=d["judge"]) for c in evaluated))
        faith_by_id = {c["id"]: f for c, f in zip(evaluated, faiths) if f is not None}

        detail: dict = {}
        all_rec, all_rr, all_f = [], [], []
        for b in GRADED_BUCKETS:
            recs, rrs, fs = [], [], []
            for c in evaluated:
                if c["bucket"] != b:
                    continue
                ranks = ranks_per_group(by_id[c["id"]], c)
                recs.append(recall_at(ranks, RECALL_K))
                rrs.append(rr(ranks))
                if c["id"] in faith_by_id:
                    fs.append(1.0 if faith_by_id[c["id"]] else 0.0)
            detail[b] = {
                "recall_at_k": _round(mean(recs)) if recs else None,
                "mrr": _round(mean(rrs)) if rrs else None,
                "faithfulness": _round(mean(fs)) if fs else None,
                "n": len(recs),
            }
            all_rec += recs
            all_rr += rrs
            all_f += fs

        if not all_rec and not all_f:
            raise RuntimeError("趋势评估无可评分样本")
    finally:
        _errs = saved_errs        # 归还调用方的记账列表(本轮失败只进私有列表,不外泄)
        if own_store:
            await store.client.close()

    return {
        "recall_at_k": _round(mean(all_rec)) if all_rec else None,
        "mrr": _round(mean(all_rr)) if all_rr else None,
        "faithfulness": _round(mean(all_f)) if all_f else None,
        "detail": detail,
        "dataset_size": len(evaluated),
        "skipped": (len(graded) - len(evaluated)) + (len(evaluated) - len(faith_by_id)),
    }


# ── 产物与主流程 ──

def _build_kpis(retrieval: dict, generation: dict | None) -> dict:
    overall = {s: retrieval[s]["overall"]["mrr"] for s in STRATEGIES}
    best = max(overall, key=lambda s: overall[s])
    gen = generation or {}
    return {
        "best_mrr": retrieval[best]["overall"]["mrr"],
        "best_mrr_strategy": best,
        "colloquial_mrr_gain": _round(retrieval["hybrid_rerank"]["C_colloquial"]["mrr"]
                                      - retrieval["dense"]["C_colloquial"]["mrr"]),
        "answer_coverage": (gen.get("answer_coverage", {}).get("hybrid_rerank", {}).get("overall")
                            if generation else None),
        "oob_correct_rate": gen.get("refusal", {}).get("rate") if generation else None,
    }


async def _count_chunks(session_factory) -> int:
    from app.repositories.knowledge_chunks import KnowledgeChunkRepo
    async with session_factory() as s:
        return len(await KnowledgeChunkRepo(s).list_all())


def drift_error(milvus_count: int, mysql_chunks: int) -> str | None:
    """两库漂移判定:Milvus 多于 MySQL(孤儿向量)或 Milvus 为空而 MySQL 有行
    (一条都没向量化)时,评估不可信;MySQL 少量多于 Milvus(pending)是正常态。"""
    if milvus_count > mysql_chunks:
        return f"Milvus {milvus_count} 条 > MySQL {mysql_chunks} 条"
    if milvus_count == 0 and mysql_chunks > 0:
        return f"Milvus 0 条 < MySQL {mysql_chunks} 条(未向量化)"
    return None


def _parse_args(argv=None) -> argparse.Namespace:
    """命令行参数:--skip-gen 只跑确定性两段(裁判上游挂了/只想快看检索侧时用)。"""
    ap = argparse.ArgumentParser(
        description="四策略(dense/bm25/hybrid/hybrid_rerank)分桶评估;--skip-gen 跳过生成段")
    ap.add_argument("--skip-gen", action="store_true",
                    help="跳过生成段(生成/裁判调用不发起),generation=null 落半份,退出码 0")
    return ap.parse_args(argv)


async def main(session_factory=None, *, skip_gen: bool = False) -> int:
    """CLI(make eval-rag)与 /api/jobs 的 eval-rag 作业同一入口;返回 0 全份 / 1 半份。

    --skip-gen 置位(CLI 专用):生成段整体跳过、按半份落盘,退出码 0(作业路径恒 False)。
    """
    settings = get_settings()
    engine = None
    if session_factory is None:
        engine = create_db_engine(settings)
        session_factory = create_session_factory(engine)
    embedder = get_embedder(settings)
    reranker = get_reranker(settings)
    store = KnowledgeVectorStore(AsyncMilvusClient(settings.milvus_uri),
                                 settings.milvus_collection, settings.embed_dim)
    llm = get_chat_model(settings, temperature=0)
    judge_model_name = settings.judge_model or settings.llm_model
    judge = get_chat_model(settings, temperature=0, model=judge_model_name)
    cases = load_cases()
    print(f"[eval] 评估集 {len(cases)} 题;embed={settings.embed_model} rerank={settings.rerank_model} "
          f"llm={settings.llm_model} judge={judge_model_name};"
          f"检索并发 {RETR_CONCURRENCY} · 生成并发 {GEN_CONCURRENCY} · 单调用超时 {CALL_TIMEOUT:.0f}s",
          flush=True)
    generation = None
    try:
        try:
            await store.ensure_collection()
        except SchemaMismatchError:
            print(f"[fatal] 集合 {settings.milvus_collection} 是旧 schema,"
                  "先跑: uv run python -m app.jobs.build_knowledge --rebuild", flush=True)
            raise
        chunk_count = await _count_chunks(session_factory)
        milvus_count = await store.count()
        drift = drift_error(milvus_count, chunk_count)
        if drift:
            print(f"[fatal] 索引漂移({drift}),评估会产出垃圾数字;"
                  "先跑 uv run python -m app.jobs.build_knowledge --rebuild", flush=True)
            return 1   # 不写产物

        retrieval, evidence_coverage, hits_by = await _deterministic(
            cases, store=store, reranker=reranker, embedder=embedder,
            session_factory=session_factory, settings=settings)

        if skip_gen:
            print("[skip-gen] 已跳过生成段(仅供检索侧快速验证)", flush=True)
        else:
            try:
                tool = make_query_faq(session_factory, settings, embedder=embedder, store=store,
                                      reranker=reranker, rewriter=llm, low_conf_sink=None)
                generation = await _generation(cases, hits_by, store=store, reranker=reranker,
                                               embedder=embedder, session_factory=session_factory,
                                               settings=settings, llm=llm, judge=judge, tool=tool)
            except Exception as e:  # noqa: BLE001 — 生成段任一异常 → 半份,检索段照常
                print(f"[warn] 生成段整体异常,generation=null 落半份: {type(e).__name__}: {e}", flush=True)

        meta = {
            "n_samples": len(cases), "kb_chunks": chunk_count, "milvus_count": milvus_count,
            "embed_model": settings.embed_model, "rerank_model": settings.rerank_model,
            "llm_model": settings.llm_model, "judge_model": judge_model_name,
            "recall_k": RECALL_K, "retrieve_k": K, "concurrency": GEN_CONCURRENCY,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        write_rag_eval_atomic({"meta": meta, "retrieval": retrieval,
                               "evidence_coverage": evidence_coverage,
                               "generation": generation,
                               "kpis": _build_kpis(retrieval, generation)})
        half = "半份 generation=null" if generation is None else ""
        print(f"[done] 产物已写 data/rag_eval.json(chunk_count={chunk_count},{half})", flush=True)

        print(f"\n==== 检索段 MRR(四策略 × 四桶;recall/证据覆盖度见产物)====", flush=True)
        print(f"{'strategy':16s}" + "".join(f"{b.split('_')[0]:>12s}" for b in GRADED_BUCKETS) + f"{'overall':>12s}", flush=True)
        for s in STRATEGIES:
            cells = "".join(f"{retrieval[s][b]['mrr']:>12.4f}" for b in GRADED_BUCKETS)
            print(f"{s:16s}{cells}{retrieval[s]['overall']['mrr']:>12.4f}", flush=True)
        k = _build_kpis(retrieval, generation)
        print("==== KPI ====", flush=True)
        tail = (f"answer_coverage={k['answer_coverage']} oob_correct_rate={k['oob_correct_rate']}"
                if generation is not None
                else "answer_coverage=null oob_correct_rate=null(生成段本次未完成)")
        print(f"best_mrr={k['best_mrr']} ({k['best_mrr_strategy']}) | "
              f"colloquial_mrr_gain={k['colloquial_mrr_gain']:+.4f} | {tail}", flush=True)
        if _errs:
            print(f"\n注:全轮有 {len(_errs)} 次调用超时/失败被记「未评上」(上游不稳),已按可用样本计。", flush=True)
        return 0 if (generation is not None or skip_gen) else 1
    finally:
        await store.client.close()   # store 恒自建:作业路径也须收,否则长驻 uvicorn 每轮漏一条 gRPC 连接
        if engine is not None:
            await engine.dispose()


if __name__ == "__main__":
    sys.exit(asyncio.run(main(skip_gen=_parse_args().skip_gen)))
