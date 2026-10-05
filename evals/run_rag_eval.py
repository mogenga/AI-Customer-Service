# evals/run_rag_eval.py
"""ch04 RAG 全链路评估:检索段(四策略 × 四桶)→ 生成段(覆盖度/上线管线/裁判)→ 产物原子写。

前置:.env 配 LLM/EMBED key;docker compose up -d;build_knowledge --rebuild 已重建到 ch04 v2
schema(存量旧 schema 会在 ensure_collection 处 fail-fast 并给出重建指引)。真外呼约 300+ 次
(40×4 检索 embed/rerank + 40×4 策略生成 + 50 上线管线改写/生成 + 40 裁判),分钟级。跑:
  make eval-rag
  # 或 env -u http_proxy -u https_proxy PYTHONIOENCODING=utf-8 uv run python evals/run_rag_eval.py
退出码:0 全份产物(generation 非空);1 半份(generation=null)。

半份语义(spec §8):生成段任一异常(裁判上游挂等)→ 产物照写、generation=null,补跑整轮即齐;
检索段单题异常记 0 分 warn 继续(不让一题炸全轮),检索段整体异常 → generation=null 的半份落盘。
评估不带改写(四策略裸问法,用户拍板「隔离变量+省改写调用」);改写只进上线管线(b 段,照
query_faq v2 流程:normalized 驱动 dense、normalized+synonyms 驱动 BM25 文本)。证据块复用
rag_judge_client._evidence_block(带 [n] 编号且 n 随条目走,T15 口径)——生成与裁判看到的
证据形态同源,编号语义不第二份。
"""
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage
from pymilvus import AsyncMilvusClient
from sqlalchemy import func, select

from app.core.artifact import write_rag_eval_atomic
from app.core.config import Settings, get_settings
from app.core.llm import get_chat_model
from app.db.engine import create_db_engine, create_session_factory
from app.db.models import KnowledgeChunkORM
from app.knowledge.embeddings import embed_query, get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore, SchemaMismatchError
from app.knowledge.query_rewrite import rewrite_query
from app.knowledge.reranker import get_reranker
from app.knowledge.retriever import retrieve, retrieve_with_rerank
from app.knowledge.texts import build_vector_text
from app.repositories.faith_cases import FaithCasesRepo
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from evals.rag_judge_client import _evidence_block, judge_answer
from evals.rag_metrics import (
    answer_coverage,
    bucket_evidence_coverage,
    bucket_mrr,
    bucket_recall,
    chunk_blob,
    first_hit_rank,
    is_refusal,
    oob_refusal_rate,
)

STRATEGIES = ("dense", "bm25", "hybrid", "hybrid_rerank")
ANSWERABLE_BUCKETS = ("A_policy", "B_model", "C_colloquial", "E_multi")
OOB_BUCKET = "D_oob"
EVAL_SET = Path(__file__).resolve().parent / "rag_eval_set.jsonl"

# 生成指令:与 System Prompt(app/prompts/chat.py 规则 2)同源措辞——「引用 [n] 角标」+
# 「证据不足输出以【无法回答】开头的说明」。评估绕过 function-calling 直接喂证据,
# 本指令承担 System Prompt 里「只基于检索证据回答」的约束角色
EVAL_ANSWER_INSTRUCTION = (
    "请基于以上证据回答用户问题,引用证据时在句末标注 [n] 角标;"
    "证据不足以回答时,输出以【无法回答】开头的说明"
)

# 检索段单题/生成段单题异常的兜底答案形态:与拒答标记同源(rag_metrics.is_refusal 计拒答)
_GENERATION_FAILURE_ANSWER = "【无法回答】(本次生成异常)"


def load_cases() -> list[dict]:
    """50 题评估集(D_oob 10 题只在生成段用);行解析炸即停——集子坏了评估无意义。"""
    rows = [json.loads(line) for line in
            EVAL_SET.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"评估集为空: {EVAL_SET}")
    return rows


async def _fetch_rows(session_factory, ids: list[int]) -> list:
    """按给定序回查 MySQL(缺行滤掉,序=检索排名序);每题独立短 session。"""
    async with session_factory() as session:
        return await KnowledgeChunkRepo(session).get_by_ids(ids)


async def _count_chunks(session_factory) -> int:
    async with session_factory() as session:
        return int((await session.execute(
            select(func.count()).select_from(KnowledgeChunkORM))).scalar_one())


def _evidence_items(rows: list, pairs: list[tuple[int, float]]) -> list[dict]:
    """检索 Top-K → query_faq v2 出参形态:{n, chunk_id, section_path, question, answer, category, score}。

    n=排名 1..k(评估喂证据按排名序,不做工具的首尾放置——放置序是工具出参数组的形态,
    编号语义由 n 承载,裁判/生成侧 _evidence_block 均按 n 编号,不受影响)。
    """
    score_by_id = dict(pairs)
    return [{"n": i, "chunk_id": r.id, "section_path": r.section_path,
             "question": r.questions, "answer": r.answer, "category": r.category,
             "score": round(score_by_id.get(r.id, 0.0), 4)}
            for i, r in enumerate(rows, start=1)]


async def _hybrid_rerank(query_dense: str, query_bm25: str, *, store, reranker,
                         embedder, session_factory, settings: Settings) -> tuple[list[dict], list[str]]:
    """hybrid_rerank 检索(query_faq v2 同款词面分工):dense 路喂 dense 词面、BM25 路+重排
    query 喂 bm25 词面 → hybrid 候选 → 回查组 texts_by_id(build_vector_text,与工具一致)
    → retrieve_with_rerank。返回 (Top-10 证据 items, 逐条 chunk_blob)——一次回查两用,
    blobs 是检索段指标事实源,items 是生成段证据(四策略裸问法与上线管线共用本入口)。"""
    query_vector = await embed_query(embedder, query_dense, settings.embed_dim)
    cand_top_k = max(settings.hybrid_candidates, settings.faq_top_k)
    cand = await store.hybrid_search_ids(query_bm25, query_vector, cand_top_k, None,
                                         settings.hybrid_candidates)
    cand_rows = await _fetch_rows(session_factory, [cid for cid, _ in cand])
    texts_by_id = {r.id: build_vector_text(r.category, r.questions, r.answer) for r in cand_rows}
    pairs = await retrieve_with_rerank(
        store=store, reranker=reranker, query_text=query_bm25, query_vector=query_vector,
        top_k=settings.faq_top_k, texts_by_id=texts_by_id, candidates=settings.hybrid_candidates)
    row_by_id = {r.id: r for r in cand_rows}
    rows = [row_by_id[cid] for cid, _ in pairs if cid in row_by_id]  # 缺行滤掉,保排名序
    return _evidence_items(rows, pairs), [chunk_blob(r) for r in rows]


async def run_retrieval_section(cases: list[dict], *, store, reranker, embedder,
                                session_factory, settings: Settings):
    """检索段:40 可答题 × 4 策略裸问法(评估不带改写)。

    返回 (retrieval, overall, evidence):
    - retrieval: {策略: {桶: {mrr, recall5, evidence_coverage}}},指标按 桶×策略 聚合;
    - overall: {策略: 整体 MRR}(KPI best_mrr 用);
    - evidence: {策略: {题 id: Top-10 证据 items}}(生成段 a 复用,不重检索)。
    单题异常记 0 分(warn 继续):往桶里塞 ([], signals)——三指标对空 blobs 全 0,分母不缩,
    「这题废了」如实进均值;检索器/store 异常不吞(整体异常由 main 兜成半份)。
    """
    bucket_cases = {s: {b: [] for b in ANSWERABLE_BUCKETS} for s in STRATEGIES}
    all_cases = {s: [] for s in STRATEGIES}
    evidence: dict[str, dict[str, list[dict]]] = {s: {} for s in STRATEGIES}
    for i, case in enumerate(cases, start=1):
        ranks = {}
        for strategy in STRATEGIES:
            try:
                if strategy == "hybrid_rerank":
                    items, blobs = await _hybrid_rerank(case["query"], case["query"],
                                                        store=store, reranker=reranker,
                                                        embedder=embedder,
                                                        session_factory=session_factory,
                                                        settings=settings)
                else:
                    query_vector = await embed_query(embedder, case["query"], settings.embed_dim)
                    pairs = await retrieve(store=store, query_text=case["query"],
                                           query_vector=query_vector, strategy=strategy,
                                           top_k=settings.faq_top_k,
                                           candidates=settings.hybrid_candidates)
                    rows = await _fetch_rows(session_factory, [cid for cid, _ in pairs])
                    blobs = [chunk_blob(r) for r in rows]
                    items = _evidence_items(rows, pairs)
            except Exception as exc:  # noqa: BLE001 — 单题记 0 分继续(计划钉死,不让一题炸全轮)
                print(f"[warn] {case['id']} {strategy} 检索失败记 0 分: "
                      f"{type(exc).__name__}: {exc}")
                blobs, items = [], []
            bucket_cases[strategy][case["bucket"]].append((blobs, case["signals"]))
            all_cases[strategy].append((blobs, case["signals"]))
            evidence[strategy][case["id"]] = items
            ranks[strategy] = first_hit_rank(blobs, case["signals"])
        print(f"[retrieve] {i}/{len(cases)} {case['id']} "
              + " ".join(f"{s}=hit@{ranks[s]}" if ranks[s] else f"{s}=miss"
                         for s in STRATEGIES))
    retrieval = {s: {b: {"mrr": round(bucket_mrr(bucket_cases[s][b]), 4),
                         "recall5": round(bucket_recall(bucket_cases[s][b], k=5), 4),
                         "evidence_coverage": round(
                             bucket_evidence_coverage(bucket_cases[s][b], k=10), 4)}
                     for b in ANSWERABLE_BUCKETS}
                 for s in STRATEGIES}
    overall = {s: round(bucket_mrr(all_cases[s]), 4) for s in STRATEGIES}
    return retrieval, overall, evidence


async def _generate_answer(llm, query: str, evidences: list[dict]) -> str:
    """证据块 + 指令 + 用户问题 → 一次生成(温度 0;证据块复用裁判侧 _evidence_block,
    生成与裁判看到的 [n] 编号形态同源)。"""
    human = (f"【证据列表】\n{_evidence_block(evidences)}\n\n【指令】{EVAL_ANSWER_INSTRUCTION}"
             f"\n\n【用户问题】\n{query}")
    msg = await llm.ainvoke([HumanMessage(content=human)])
    return msg.text


async def run_generation_section(cases: list[dict], answerable: list[dict], oob_cases: list[dict],
                                 *, rewriter, judge, judge_model_name: str, evidence,
                                 store, reranker, embedder, session_factory,
                                 settings: Settings) -> tuple[dict, float]:
    """生成段:a 四策略答案覆盖度 → b 上线管线 50 题 → c 忠实度裁判+台账 → d 库外拒答率。

    返回 (generation, online_coverage)——online_coverage 是上线管线 40 可答题覆盖度
    (KPI answer_coverage;与四策略覆盖度分开,不混进产物 generation)。
    单题生成异常 → 记拒答形态答案 warn 继续(计拒答,不炸);judge_answer 异常原样上抛
    (T15 契约:绝不吞错伪装判定)→ main 兜成 generation=null 半份。
    """
    # ── a. 四策略答案覆盖度:40 可答题 × 4 策略,直接喂该策略检索 Top-10 证据 ──
    coverage_by_strategy = {}
    for strategy in STRATEGIES:
        answers = []
        for case in answerable:
            try:
                answers.append(await _generate_answer(rewriter, case["query"],
                                                      evidence[strategy][case["id"]]))
            except Exception as exc:  # noqa: BLE001 — 单题生成失败计拒答(计划钉死)
                print(f"[warn] {case['id']} {strategy} 生成失败计拒答: "
                      f"{type(exc).__name__}: {exc}")
                answers.append(_GENERATION_FAILURE_ANSWER)
        coverage_by_strategy[strategy] = round(answer_coverage(answers), 4)
        print(f"[coverage] {strategy}: {coverage_by_strategy[strategy]}")

    # ── b. 上线管线 50 题全跑:rewrite_query → hybrid_rerank → 同 a 的生成 ──
    online_evidence: dict[str, list[dict]] = {}
    online_answers: dict[str, str] = {}
    for i, case in enumerate(cases, start=1):
        try:
            rewrite = await rewrite_query(rewriter, case["query"])  # 失败降级 (原话, []) 不挡检索
            # _hybrid_rerank 返回 (items, blobs):b 段只要证据 items——T16 真跑抓过没解包
            # 把整只元组传进生成侧的 AttributeError,回归钉在 tests/test_rag_eval_generation.py
            items, _blobs = await _hybrid_rerank(
                rewrite.normalized, " ".join([rewrite.normalized, *rewrite.synonyms]),
                store=store, reranker=reranker, embedder=embedder,
                session_factory=session_factory, settings=settings)
        except Exception as exc:  # noqa: BLE001 — 检索异常按零召回兜,不炸整轮
            print(f"[warn] {case['id']} 上线管线检索失败: {type(exc).__name__}: {exc}")
            items = []
        if not items:
            ans = "【无法回答】未检索到相关知识"  # 镜像检索闸零召回路径,不空外呼
        elif (top1 := max((it.get("score", 0.0) for it in items), default=0.0)) < settings.rerank_refusal_threshold:
            # 镜像生产低分检索闸(T20 裁决①):top1 低于阈值不生成,与生产同口径计拒答。
            # 旧口径(仅自评闸)下 oob_refusal_rate=0.8 是下界;本口径是生产真实行为。
            ans = f"【无法回答】检索证据不足(重排 top1 {top1:.3f} 低于阈值 {settings.rerank_refusal_threshold})"
        else:
            try:
                ans = await _generate_answer(rewriter, case["query"], items)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] {case['id']} 上线管线生成失败计拒答: "
                      f"{type(exc).__name__}: {exc}")
                ans = _GENERATION_FAILURE_ANSWER
        online_evidence[case["id"]] = items
        online_answers[case["id"]] = ans
        print(f"[online] {i}/{len(cases)} {case['id']} "
              f"{'拒答' if is_refusal(ans) else '回答'} 证据 {len(items)} 条")

    # ── c. 忠实度:只判上线管线(40 可答题),verdict 按 4 桶聚合;hallucination 落台账 ──
    faithfulness = {b: {"faithful": 0, "total": 0} for b in ANSWERABLE_BUCKETS}
    faith_cases: list[dict] = []
    for case in answerable:
        verdict = await judge_answer(judge, case["query"], online_evidence[case["id"]],
                                     online_answers[case["id"]])
        bucket = faithfulness[case["bucket"]]
        bucket["total"] += 1
        if verdict["verdict"] == "faithful":
            bucket["faithful"] += 1
            continue
        print(f"[judge] {case['id']} hallucination: {verdict['reason']}")
        record = {"eval_id": case["id"], "bucket": case["bucket"], "query": case["query"],
                  "answer": online_answers[case["id"]], "reason": verdict["reason"],
                  "citations": online_evidence[case["id"]], "judge_model": judge_model_name}
        faith_cases.append(record)
        # 每次落台账独立短 session(repo 自带 commit);返回 (id, recurred) 本轮不用
        async with session_factory() as session:
            await FaithCasesRepo(session).upsert_case(
                eval_id=record["eval_id"], bucket=record["bucket"], query=record["query"],
                strategy="hybrid_rerank", answer=record["answer"], reason=record["reason"],
                citations=record["citations"], judge_model=record["judge_model"])

    # ── d. 库外拒答率:D_oob 10 题的上线管线答案 is_refusal 占比 ──
    oob_rate = round(oob_refusal_rate([online_answers[c["id"]] for c in oob_cases]), 4)
    n_refusal = sum(1 for c in oob_cases if is_refusal(online_answers[c["id"]]))
    print(f"[oob] D_oob 拒答 {n_refusal}/{len(oob_cases)} = {oob_rate}")
    print(f"[faith] faithful "
          f"{sum(b['faithful'] for b in faithfulness.values())}"
          f"/{sum(b['total'] for b in faithfulness.values())}; "
          + " ".join(f"{b}={faithfulness[b]['faithful']}/{faithfulness[b]['total']}"
                     for b in ANSWERABLE_BUCKETS))
    return {"answer_coverage": coverage_by_strategy,
            "faithfulness": faithfulness,
            "oob_refusal_rate": oob_rate,
            "faithfulness_cases": faith_cases}, round(
        answer_coverage([online_answers[c["id"]] for c in answerable]), 4)


def _print_summary(retrieval: dict, overall: dict, kpis: dict, generation: dict | None) -> None:
    """终端分桶摘要表(策略×桶 MRR 小表 + KPI 行);完整三指标在产物里。"""
    print("\n==== 检索段 MRR(四策略 × 四桶;recall5/证据覆盖度见 data/rag_eval.json)====")
    print(f"{'strategy':<16}{'A_policy':>10}{'B_model':>10}{'C_colloquial':>14}"
          f"{'E_multi':>10}{'overall':>10}")
    for s in STRATEGIES:
        cells = "".join(f"{retrieval[s][b]['mrr']:>10.4f}" if b in retrieval[s] else f"{'-':>10}"
                        for b in ANSWERABLE_BUCKETS)
        print(f"{s:<16}{cells}{overall[s]:>10.4f}")
    print("==== KPI ====")
    tail = (f"answer_coverage={kpis['answer_coverage']} "
            f"oob_refusal_rate={kpis['oob_refusal_rate']}"
            if generation is not None else
            "answer_coverage=null oob_refusal_rate=null(生成段本次未完成)")
    gain = kpis["colloquial_mrr_gain"]
    print(f"best_mrr={kpis['best_mrr']} ({kpis['best_mrr_strategy']}) | "
          f"colloquial_mrr_gain={gain:+.4f} | {tail}")


async def main(session_factory=None) -> int:
    """CLI(make eval-rag)与 /api/jobs 的 eval-rag 作业同一入口;返回 0 全份 / 1 半份。

    session_factory 注入(作业路径:复用 app 引擎,不 dispose 注入件)或缺省自建(CLI 路径:
    finally dispose)。其余依赖现场构造:embedder/reranker 走唯一构造处(进程级缓存),
    store 现建并先 ensure_collection(旧 schema fail-fast 带重建指引),双 LLM temperature=0
    (rewriter 改写+生成;judge 裁判,judge_model 配了就用它,空取 llm_model)。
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
    rewriter = get_chat_model(settings, temperature=0)
    judge_model_name = settings.judge_model or settings.llm_model
    judge = get_chat_model(settings, temperature=0, model=judge_model_name)

    cases = load_cases()
    answerable = [c for c in cases if c["bucket"] in ANSWERABLE_BUCKETS]
    oob_cases = [c for c in cases if c["bucket"] == OOB_BUCKET]
    print(f"[eval] 评估集 {len(cases)} 题(可答 {len(answerable)} + 库外 {len(oob_cases)}),"
          f"embed={settings.embed_model} rerank={settings.rerank_model} judge={judge_model_name}")
    try:
        try:  # T5 部署注记:存量 ch03 旧 schema 会 fail-fast,给重建指引再原样抛
            await store.ensure_collection()
        except SchemaMismatchError:
            print(f"[fatal] 集合 {settings.milvus_collection} 是 ch03 旧 schema,"
                  "先跑: uv run python -m app.jobs.build_knowledge --rebuild")
            raise
        chunk_count = await _count_chunks(session_factory)

        # ── 检索段:单题异常记 0 分;整体异常 → 半份(generation=null)落盘 ──
        retrieval = {s: {} for s in STRATEGIES}
        overall = {s: 0.0 for s in STRATEGIES}
        evidence: dict[str, dict[str, list[dict]]] = {s: {} for s in STRATEGIES}
        retrieval_ok = True
        try:
            retrieval, overall, evidence = await run_retrieval_section(
                answerable, store=store, reranker=reranker, embedder=embedder,
                session_factory=session_factory, settings=settings)
        except Exception as exc:  # noqa: BLE001 — 半份语义:检索段整体异常产物仍写
            retrieval_ok = False
            print(f"[warn] 检索段整体异常,generation=null 落半份: {type(exc).__name__}: {exc}")

        # ── 生成段:任一异常 → generation=null;检索段整体挂了直接跳过(证据全无,跑了也是垃圾) ──
        generation = None
        online_coverage = None
        if retrieval_ok:
            try:
                generation, online_coverage = await run_generation_section(
                    cases, answerable, oob_cases, rewriter=rewriter, judge=judge,
                    judge_model_name=judge_model_name, evidence=evidence, store=store,
                    reranker=reranker, embedder=embedder, session_factory=session_factory,
                    settings=settings)
            except Exception as exc:  # noqa: BLE001 — 半份语义(T15:裁判异常原样上抛由本层兜)
                generation, online_coverage = None, None
                print(f"[warn] 生成段整体异常,generation=null 落半份: "
                      f"{type(exc).__name__}: {exc}")
        best_strategy = max(STRATEGIES, key=lambda s: overall[s])  # 并列取 STRATEGIES 序靠前
        colloquial = (retrieval["hybrid_rerank"].get("C_colloquial", {}).get("mrr", 0.0)
                      - retrieval["dense"].get("C_colloquial", {}).get("mrr", 0.0))
        artifact = {
            "meta": {"eval_set_count": len(cases), "chunk_count": chunk_count,
                     "embed_model": settings.embed_model, "rerank_model": settings.rerank_model,
                     "judge_model": judge_model_name,
                     "finished_at": datetime.now().isoformat(timespec="seconds")},
            "retrieval": retrieval,
            "generation": generation,
            "kpis": {"best_mrr": overall[best_strategy],
                     "best_mrr_strategy": best_strategy,
                     "colloquial_mrr_gain": round(colloquial, 4),
                     # 生成段挂了 → 生成侧 KPI 置 null(API 只读不重算,页面显示「本次未完成」)
                     "answer_coverage": online_coverage,
                     "oob_refusal_rate": generation["oob_refusal_rate"] if generation else None},
        }
        write_rag_eval_atomic(artifact)
        print(f"[done] 产物已写 data/rag_eval.json(chunk_count={chunk_count},"
              f"{'全份' if generation is not None else '半份 generation=null'})")
        _print_summary(retrieval, overall, artifact["kpis"], generation)
        return 0 if generation is not None else 1
    finally:
        await store.client.close()   # store 恒自建:作业路径也须收,否则长驻 uvicorn 每跑一轮漏一条 gRPC 连接
        if engine is not None:  # 仅 CLI 自建引擎才收;作业路径的注入件归 app 管
            await engine.dispose()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
