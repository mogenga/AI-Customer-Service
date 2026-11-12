# evals/_calibrate_evidence_confidence.py
"""ch09 T14:图级证据置信闸阈值 τ 的评估集校准(spec D10)。数据类任务,验收 = 产物 JSON。

取样口径决定 τ 有没有意义:生产里 query_faq 工具闸(ch04 检索闸)已先把零召回与
top1 < rerank_refusal_threshold 的题拦在图外,图级 confidence_gate 根本看不到它们。
本脚本因此:
  1) 绕工具闸,直接调 _search("hybrid_rerank", ...) 拿原始 reranked 证据(复用 ch04
     评估的检索实现与 _try 重试语义,检索并发 5);
  2) 模拟工具闸:检索失败(None)→ skipped;证据空或 top1 < rerank_refusal_threshold
     → tool_gate_blocked,不进图级闸样本;
  3) 放行子集上算 compute_evidence_confidence;A/B/C/E 记 answerable,D_oob 记 absent;
  4) τ ∈ [0.05, 0.95] 步长 0.01 扫描:pass_rate = 可答中 confidence ≥ τ 的比例,
     leak_rate = 库外中 confidence ≥ τ 的比例,Youden J = pass_rate − leak_rate;
     取 J 最大点,并列取最小 τ(对可答题更宽松,少误拒可答题)。

退化情形(实跑出现过,必须诚实落盘而不是硬编一个 τ):工具闸把 D_oob 全拦了 →
图级闸的 absent 样本为空 → Youden J 无定义。此时产物照写(分布 n=0、scan 里
leak/J 为 null、recommended 四项 null、meta.status=no_recommendation),报告打印
「无法校准」与工具闸拦截明细,退出码 2。绝不把「没有应拒样本」当成 0 误放。
2026-11-12 该情形真实发生(10 道 D_oob 最高 top1 = 0.0398 ≪ 0.11),故扩集:
新增 `D_oob_hard` 桶(工具闸放行、证据不足以作答的邻域问题),absent 人群
= `D_oob` ∪ `D_oob_hard`。新桶只服务本校准,ch04 四策略报告与趋势流水线
都不认它(`GRADED_BUCKETS`/`OOB_BUCKET` 未改动)。

产物 data/evidence_confidence_calibration.json:meta(含 per_bucket 与 dataset_note)/
distribution / scan / recommended / tool_gate_blocked / absent_cases(新桶逐题
id+query+confidence+top1,供审计),全部浮点 3 位小数,ensure_ascii=False,原子写。

跑:NO_PROXY='*' no_proxy='*' uv run python evals/_calibrate_evidence_confidence.py
退出码:0 = 推荐 τ 存在且两条验收目标都达标;2 = 产物已写但无推荐/未达标;
       1 = 前置失败(Schema 漂移/索引漂移/上游全挂),不写产物。
"""
import asyncio
import collections
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 仓库根:import app.*
sys.path.insert(0, str(Path(__file__).resolve().parent))      # evals/:裸 import 同目录评估件

from pymilvus import AsyncMilvusClient  # noqa: E402

import run_rag_eval as rag_eval  # noqa: E402  (_errs:重试后仍失败的调用记账)
from run_rag_eval import (  # noqa: E402
    GRADED_BUCKETS, OOB_BUCKET, _count_chunks, _round, _search, drift_error, load_cases,
)

from app.core.config import get_settings  # noqa: E402
from app.db.engine import create_db_engine, create_session_factory  # noqa: E402
from app.graph.nodes.retrieval import cap_evidence  # noqa: E402
from app.knowledge.embeddings import get_embedder  # noqa: E402
from app.knowledge.milvus_store import KnowledgeVectorStore, SchemaMismatchError  # noqa: E402
from app.knowledge.reranker import get_reranker  # noqa: E402
from app.services.evidence_confidence import compute_evidence_confidence  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "evidence_confidence_calibration.json"
DATASET_REL = "evals/rag_eval_set.jsonl"
# 2026-11-12 扩集:工具闸放行但证据不足以作答的邻域问题,只服务本校准。
# run_rag_eval 的 GRADED_BUCKETS/OOB_BUCKET 都不含它,ch04 报告与趋势流水线零影响。
HARD_OOB_BUCKET = "D_oob_hard"
ABSENT_BUCKETS = (OOB_BUCKET, HARD_OOB_BUCKET)
DATASET_NOTE = ("2026-11-12 扩集:新增 D_oob_hard 桶(工具闸放行、证据不足以作答的"
                "邻域问题,should_refuse=true),使图级闸的应拒人群非空、τ 可识别。"
                "该桶只用于证据置信度校准,ch04 四策略报告与评估趋势流水线均不读取。")
STRATEGY = "hybrid_rerank"
TAU_MIN, TAU_MAX = 0.05, 0.95   # 扫描区间(含两端),步长 0.01
TARGET_LEAK = 0.10              # 验收:库外误放率 ≤ 1/10
TARGET_REJECT = 0.02            # 验收:可答误拒率 ≤ 1/50


def _stats(values: list[float]) -> dict:
    """分位统计(min/p25/p50/p75/max/n):inclusive 线性插值,空组各值为 None、n=0。"""
    vals = sorted(values)
    if not vals:
        return {"min": None, "p25": None, "p50": None, "p75": None, "max": None, "n": 0}
    if len(vals) == 1:
        q1 = q2 = q3 = vals[0]
    else:
        q1, q2, q3 = statistics.quantiles(vals, n=4, method="inclusive")
    return {"min": _round(vals[0]), "p25": _round(q1), "p50": _round(q2),
            "p75": _round(q3), "max": _round(vals[-1]), "n": len(vals)}


def scan_thresholds(answerable: list[float], absent: list[float]) -> list[dict]:
    """τ 扫描(未 round,产物侧再收);absent 为空时 leak_rate/youden_j 为 None(分母不存在)。"""
    rows = []
    for i in range(round(TAU_MIN * 100), round(TAU_MAX * 100) + 1):
        t = i / 100
        pass_rate = sum(1 for c in answerable if c >= t) / len(answerable)
        if absent:
            leak_rate = sum(1 for c in absent if c >= t) / len(absent)
            youden_j = pass_rate - leak_rate
        else:
            leak_rate = youden_j = None
        rows.append({"t": t, "pass_rate": pass_rate, "leak_rate": leak_rate,
                     "youden_j": youden_j})
    return rows


def recommend(scan: list[dict]) -> dict | None:
    """J 最大点;并列取最小 τ(扫描升序,1e-12 容差防浮点假严格大于);无 J 返回 None。"""
    scored = [row for row in scan if row["youden_j"] is not None]
    if not scored:
        return None
    best = scored[0]
    for row in scored[1:]:
        if row["youden_j"] > best["youden_j"] + 1e-12:
            best = row
    return best


def _write_atomic(data: dict, path: Path) -> None:
    """同目录 tmp 写完 replace:读者永远只见整份旧产物或整份新产物(core/artifact 同款)。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _fmt(v, nd: int = 3) -> str:
    return "    —" if v is None else f"{v:.{nd}f}"


def _acceptance(answerable: list[float], absent: list[float], tau: float) -> dict:
    """τ 处的验收数:可答误拒率与库外误放率(各带分子/分母);absent 空 → leak 无定义。"""
    reject_n = sum(1 for c in answerable if c < tau)
    out = {"reject_n": reject_n, "reject_rate": reject_n / len(answerable) if answerable else None,
           "leak_n": None, "leak_rate": None}
    if absent:
        out["leak_n"] = sum(1 for c in absent if c >= tau)
        out["leak_rate"] = out["leak_n"] / len(absent)
    return out


def _verdict(answerable: list[float], absent: list[float], best: dict | None) -> tuple[str, dict | None]:
    """(产物 status, 验收数):无推荐 → no_recommendation;J 有定义则按两条目标判 ok/not_met。"""
    if best is None:
        return "no_recommendation", None
    acc = _acceptance(answerable, absent, best["t"])
    met = (acc["leak_rate"] is not None and acc["leak_rate"] <= TARGET_LEAK + 1e-12
           and acc["reject_rate"] is not None and acc["reject_rate"] <= TARGET_REJECT + 1e-12)
    return ("ok" if met else "not_met"), acc


def _print_report(*, cases, answerable, absent, blocked, blocked_confs, absent_cases, skipped,
                  scan, best, acc, status, totals, settings, mysql_count, milvus_count,
                  capped_diff: int) -> None:
    """终端中文报告(分布表 + 每 0.05 一行的扫描 + 推荐/无法校准 + 工具闸拦截数)。"""
    n_answerable, n_absent = len(answerable), len(absent)
    print(f"\n=== ch09 T14 证据置信度阈值校准(spec D10)===", flush=True)
    print(f"评估集:{DATASET_REL}({len(cases)} 题:可答 {totals['answerable']} / "
          f"库外 {totals['absent']})", flush=True)
    print(f"索引:Milvus {milvus_count} 条 · MySQL knowledge_chunks {mysql_count} 条", flush=True)
    print(f"工具闸模拟:rerank_refusal_threshold={settings.rerank_refusal_threshold:.3f};"
          f"检索失败记 skipped {skipped} 题", flush=True)
    print(f"工具闸提前拦下(不进图级闸样本):可答 {blocked['answerable']} 题、"
          f"库外 {blocked['absent']} 题", flush=True)
    print(f"图级闸样本:可答 {n_answerable} 题、库外 {n_absent} 题", flush=True)
    if blocked_confs:
        print("被工具闸拦下题的 confidence(仅诊断,不计入样本):"
              f"最小 {min(blocked_confs):.3f} / 最大 {max(blocked_confs):.3f}", flush=True)

    print("\n-- 图级闸样本 confidence 分布(工具闸放行后)--", flush=True)
    print(f"{'组别':<12s}{'n':>5s}{'min':>9s}{'p25':>9s}{'p50':>9s}{'p75':>9s}{'max':>9s}",
          flush=True)
    for name, vals in (("answerable", answerable), ("absent", absent)):
        s = _stats(vals)
        print(f"{name:<12s}{s['n']:>5d}" + "".join(
            f"{_fmt(s[k]):>9s}" for k in ("min", "p25", "p50", "p75", "max")), flush=True)

    print("\n-- τ 扫描(Youden J = 可答通过率 − 库外放行率;每 0.05 一行,产物含 0.01 全量)--",
          flush=True)
    for row in scan:
        if round(row["t"] * 100) % 5 == 0:
            mark = "  ← 推荐" if row is best else ""
            print(f"τ={row['t']:.2f}  pass={row['pass_rate']:.3f}  "
                  f"leak={_fmt(row['leak_rate'])}  J={_fmt(row['youden_j'])}{mark}", flush=True)

    print("\n-- 推荐阈值 --", flush=True)
    if best is None:
        print("无法校准:工具闸放行子集里没有应拒(D_oob)样本,Youden J 无定义。", flush=True)
        print(f"验收目标(分母 = 工具闸放行子集):库外误放 —(分母 0,无定义);"
              f"可答误拒需 ≤ {TARGET_REJECT:.2f}(可答题 {n_answerable} 题)。", flush=True)
        print("结论:不推荐任何 τ,不改默认值;数字原样记录,由用户裁定。", flush=True)
    else:
        print(f"τ = {best['t']:.2f}(Youden J = {best['youden_j']:+.3f};"
              f"pass_rate = {best['pass_rate']:.3f},leak_rate = {best['leak_rate']:.3f})",
              flush=True)
        print(f"验收(分母 = 工具闸放行子集):库外误放 "
              f"{acc['leak_n']}/{n_absent} = {acc['leak_rate']:.3f} "
              f"≤ {TARGET_LEAK:.2f} {'✓' if acc['leak_rate'] <= TARGET_LEAK + 1e-12 else '✗'};"
              f"可答误拒 {acc['reject_n']}/{n_answerable} = {acc['reject_rate']:.3f} "
              f"≤ {TARGET_REJECT:.2f} {'✓' if acc['reject_rate'] <= TARGET_REJECT + 1e-12 else '✗'}",
              flush=True)
        print("结论:" + ("达标 → 可回填 Settings.evidence_confidence_threshold"
                         if status == "ok" else "未达标 → 不改默认值,数字原样记录,由用户裁定"),
              flush=True)

    if capped_diff:
        print(f"[注意] {capped_diff} 题经生产 cap_evidence(top{settings.rerank_top_k}) 截断后 "
              "confidence 变化,校准口径需复核", flush=True)
    else:
        print(f"生产 top{settings.rerank_top_k} 截断不影响任何一题的 confidence"
              "(top1/top2/n_eff 均落在前五条内)", flush=True)
    if blocked["ids"]:
        print(f"工具闸拦下明细:{', '.join(blocked['ids'])}", flush=True)
    if absent_cases:
        print("\n-- 扩集桶 D_oob_hard 逐题(工具闸放行,供审计)--", flush=True)
        for c in sorted(absent_cases, key=lambda c: c["id"]):
            print(f"{c['id']}  conf={c['confidence']:.3f}  top1={c['top1']:.3f}  {c['query']}",
                  flush=True)
    if rag_eval._errs:
        print(f"注:全轮 {len(rag_eval._errs)} 次调用重试后仍失败(按 skipped 计,不进分母)。",
              flush=True)


async def main() -> int:
    # Windows 控制台默认 GBK:报告全是中文,重定向时按 UTF-8 输出,别写成乱码
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    settings = get_settings()
    cases = load_cases()
    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)
    embedder, reranker = get_embedder(settings), get_reranker(settings)
    store = KnowledgeVectorStore(AsyncMilvusClient(settings.milvus_uri),
                                 settings.milvus_collection, settings.embed_dim)
    try:
        try:
            await store.ensure_collection()
        except SchemaMismatchError:
            print(f"[fatal] 集合 {settings.milvus_collection} 是旧 schema,"
                  "先跑: uv run python -m app.jobs.build_knowledge --rebuild", flush=True)
            return 1
        mysql_count = await _count_chunks(session_factory)
        milvus_count = await store.count()
        drift = drift_error(milvus_count, mysql_count)
        if drift:
            print(f"[fatal] 索引漂移({drift}),校准会产出垃圾阈值;"
                  "先跑 uv run python -m app.jobs.build_knowledge --rebuild", flush=True)
            return 1

        # 1) 绕工具闸拿原始 reranked 证据(并发与重试语义全在 _search/_try 内)
        total, done = len(cases), 0

        async def _tick(coro):
            nonlocal done
            try:
                return await coro
            finally:
                done += 1
                if done % 10 == 0 or done == total:
                    print(f"[calib] 检索 {done}/{total}", flush=True)

        print(f"[calib] 评估集 {len(cases)} 题 · {STRATEGY} · 检索并发 "
              f"{rag_eval.RETR_CONCURRENCY}(_search 内) · 工具闸阈值 "
              f"{settings.rerank_refusal_threshold:.3f}", flush=True)
        results = await asyncio.gather(*(_tick(
            _search(STRATEGY, c, store=store, reranker=reranker, embedder=embedder,
                    session_factory=session_factory, settings=settings)) for c in cases))

        # 2)+3) 模拟工具闸 → 放行子集算 confidence,按桶分组
        answerable: list[float] = []
        absent: list[float] = []
        absent_cases: list[dict] = []     # 新桶逐题明细(审计用:τ 是不是被某一类题带偏)
        blocked = {"answerable": 0, "absent": 0, "ids": []}
        blocked_confs: list[float] = []   # 诊断:被拦题若到图级闸会是几分(不进样本)
        totals = {"answerable": 0, "absent": 0}
        per_bucket = collections.Counter(case["bucket"] for case in cases)
        skipped = capped_diff = 0
        for case, items in zip(cases, results):
            if case["bucket"] in ABSENT_BUCKETS:
                group = "absent"
            elif case["bucket"] in GRADED_BUCKETS:
                group = "answerable"
            else:
                raise ValueError(f"未知 bucket: {case['bucket']}(题 {case['id']})")
            totals[group] += 1
            if items is None:            # 上游失败(重试后仍失败):未评上,不进任何分母
                skipped += 1
                continue
            score, _signals = compute_evidence_confidence(items)
            # _evidence_items 按重排名次构造(n=1 在首位),与工具 _gate_reason 的 ranked[0] 同源
            if not items or items[0]["score"] < settings.rerank_refusal_threshold:
                blocked[group] += 1
                blocked["ids"].append(case["id"])
                blocked_confs.append(score)
                continue
            (answerable if group == "answerable" else absent).append(score)
            if case["bucket"] == HARD_OOB_BUCKET:
                absent_cases.append({"id": case["id"], "query": case["query"],
                                     "confidence": _round(score),
                                     "top1": _round(items[0]["score"] if items else None)})
            # 生产图拿到的是 cap_evidence(top rerank_top_k) 后的证据:核对口径是否等价
            capped = cap_evidence(items, settings.rerank_top_k)
            if compute_evidence_confidence(capped)[0] != score:
                capped_diff += 1

        if not answerable:
            print(f"[fatal] 工具闸放行子集里没有可答样本(检索失败 {skipped} 题),"
                  "pass_rate 无从计算;检查索引后重跑,不写产物", flush=True)
            return 1

        # 4) 扫描 τ;absent 为空时 J 无定义(recommend 返回 None,产物记 no_recommendation)
        scan = scan_thresholds(answerable, absent)
        best = recommend(scan)
        status, acc = _verdict(answerable, absent, best)
        data = {
            "meta": {
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "dataset": DATASET_REL,
                "dataset_note": DATASET_NOTE,
                "n_cases": len(cases),
                "per_bucket": dict(sorted(per_bucket.items())),
                "n_answerable": len(answerable),
                "n_absent": len(absent),
                "n_tool_gate_blocked": blocked["answerable"] + blocked["absent"],
                "n_skipped": skipped,
                "strategy": STRATEGY,
                "models": {"embed_model": settings.embed_model,
                           "rerank_model": settings.rerank_model},
                "rerank_refusal_threshold": _round(settings.rerank_refusal_threshold),
                "kb_chunks": mysql_count,
                "milvus_count": milvus_count,
                "status": status,
            },
            "distribution": {"answerable": _stats(answerable), "absent": _stats(absent)},
            "scan": [{"t": _round(r["t"]), "pass_rate": _round(r["pass_rate"]),
                      "leak_rate": _round(r["leak_rate"]), "youden_j": _round(r["youden_j"])}
                     for r in scan],
            "recommended": {"threshold": _round(best["t"]) if best else None,
                            "youden_j": _round(best["youden_j"]) if best else None,
                            "pass_rate": _round(best["pass_rate"]) if best else None,
                            "leak_rate": _round(best["leak_rate"]) if best else None},
            "tool_gate_blocked": {"answerable": blocked["answerable"],
                                  "absent": blocked["absent"],
                                  "ids": sorted(blocked["ids"])},
            # 新桶逐题分数(审计):τ 若有偏,能立刻看出是被哪一类邻域问题带偏的
            "absent_cases": sorted(absent_cases, key=lambda c: c["id"]),
        }
        _write_atomic(data, OUT_PATH)
        _print_report(
            cases=cases, answerable=answerable, absent=absent, blocked=blocked,
            blocked_confs=blocked_confs, absent_cases=absent_cases, skipped=skipped,
            scan=scan, best=best, acc=acc, status=status, totals=totals, settings=settings,
            mysql_count=mysql_count, milvus_count=milvus_count, capped_diff=capped_diff)
        print(f"\n产物已写 {OUT_PATH.relative_to(ROOT)}", flush=True)
        return 0 if status == "ok" else 2
    finally:
        await store.client.close()
        await engine.dispose()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
