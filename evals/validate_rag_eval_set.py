# evals/validate_rag_eval_set.py
"""评估集自检(ch04):手写 ground truth 靠这个脚本兜住,不靠人眼。

对齐参考实现(ch04 eval 自检)的口径,查六件事:
  1) id 与 query 不重复;A/B/C/D 四桶各 10 题,E_multi ≥10(多跳为扩集桶,允许加题);
     2026-11-12 起另有 D_oob_hard ≥12(只服务 ch09 T14 置信度校准,ch04 报告不读它);
  2) 可作答桶 expect_section 在知识库里至少命中一个小节(命中 0 个 = 这题永远算漏);
  3) expect_points 必须逐字(去空白后)出现在目标小节文本里——证据覆盖度是机械子串匹配,
     要点写得再对、只要库里不是这么写的,分数就永远上不去;
     跨文档桶(E_multi)写 expect_sections_all:每一组都必须能命中小节,要点在这几组的并集里查;
  4) D 桶不能带 ground truth,should_refuse 必须为 true;可作答桶反之;
  5) 提示 expect_section 判得过松的题(一个别名命中超过 LIMIT 个小节,recall 会虚高);
  6) D_oob query 的 deny 词表不得撞库(库外题撞库内内容 = 这题实际可答,自检不通过)。
     D_oob_hard 不做这条:它按设计必须语义贴近库内措辞才能过工具闸,「撞词」是特性;
     是否真属于库外由人工构造 + 校准实跑(top1 ≥ 0.11 且事实不在语料里)共同保证。

正文事实源:data/knowledge/*.md 就地切块(与建库同一套 chunker,不依赖 Milvus/MySQL),
按 section_path 聚合 question:answer——与评估时的证据文本形态一致。
跑:uv run python evals/validate_rag_eval_set.py;退出码:全过 0,有错 1。
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.knowledge.chunker import chunk_document  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVALSET = ROOT / "evals" / "rag_eval_set.jsonl"
KB_DIR = ROOT / "data" / "knowledge"
GRADED_BUCKETS = ("A_policy", "B_model", "C_colloquial", "E_multi")
# D_oob_hard(2026-11-12 扩集):工具闸放行但证据不足以作答的邻域问题,只服务 ch09 T14
# 证据置信度校准;ch04 四策略报告与趋势流水线都不读它,故不计入下面的四桶/扩集桶约束。
HARD_OOB_BUCKET = "D_oob_hard"
ALL_BUCKETS = ("A_policy", "B_model", "C_colloquial", "D_oob", HARD_OOB_BUCKET, "E_multi")
EXACT_BUCKETS = ("A_policy", "B_model", "C_colloquial", "D_oob")  # 四桶须恰各 10 题
E_MULTI_MIN = 10  # E_multi 为扩集桶:只设下限,允许 >10
HARD_OOB_MIN = 12  # D_oob_hard 只服务校准:至少 12 题才有统计意义
LOOSE_LIMIT = 4  # 一个 expect_section 别名命中超过这么多小节就提示判松

# D 桶 deny 词表:这些词只应出现在库外问题里;命中语料 = 该题实际可答,自检不通过
# («海外» 不在表内:商品FAQ 配送段出现过,不能当 deny 词)
DENY_WORDS = ["门店", "自提", "比特币", "手机", "平板", "代写", "论文", "国外", "跨境",
              "新加坡", "以旧换新", "回收", "殡葬", "租赁", "总部"]


def _norm(s: str) -> str:
    return "".join((s or "").split())  # 去所有空白,兼容"每 2 周"↔"每2周"


def _kb_text_by_section() -> dict[str, str]:
    """data/knowledge/*.md 就地切块,按 section_path 聚合 question:answer(与评估证据同形态)。"""
    out: dict[str, str] = collections.defaultdict(str)
    for md in sorted(KB_DIR.glob("*.md")):
        for c in chunk_document(md.read_text(encoding="utf-8"), content_type="policy"):
            out[c.section_path] += f"{c.questions}:{c.answer}\n"
    return dict(out)


def main() -> int:
    rows = [json.loads(ln) for ln in open(EVALSET, encoding="utf-8")]
    text_by_section = _kb_text_by_section()
    all_text = _norm("".join(text_by_section.values()))
    errs: list[str] = []
    warns: list[str] = []

    # 1) 结构:id/query 不重复;A/B/C/D 四桶各 10 题,E_multi ≥10(扩集桶,允许加题)
    for label, values in (("id", [r["id"] for r in rows]),
                          ("query", [r["query"] for r in rows])):
        dup = [v for v, n in collections.Counter(values).items() if n > 1]
        if dup:
            errs.append(f"{label} 重复:{dup}")
    per_bucket = collections.Counter(r["bucket"] for r in rows)
    if set(per_bucket) != set(ALL_BUCKETS):
        errs.append(f"桶集合不对(缺桶/多桶):{dict(per_bucket)}")
    else:
        off = {b: per_bucket[b] for b in EXACT_BUCKETS if per_bucket[b] != 10}
        if off:
            errs.append(f"A/B/C/D 四桶须各 10 题:{off}")
        if per_bucket["E_multi"] < E_MULTI_MIN:
            errs.append(f"E_multi 少于 {E_MULTI_MIN} 题:{per_bucket['E_multi']}")
        if per_bucket[HARD_OOB_BUCKET] < HARD_OOB_MIN:
            errs.append(f"{HARD_OOB_BUCKET} 少于 {HARD_OOB_MIN} 题:"
                        f"{per_bucket[HARD_OOB_BUCKET]}")

    cand_hist: collections.Counter = collections.Counter()
    for r in rows:
        rid = r["id"]
        # 4) D 桶/可作答桶的 ground truth 与 should_refuse 自洽
        if r["bucket"] in ("D_oob", HARD_OOB_BUCKET):
            if r["expect_section"] or r["expect_points"]:
                errs.append(f"{rid}:D 桶不该带 ground truth")
            if not r["should_refuse"]:
                errs.append(f"{rid}:D 桶 should_refuse 必须为 true")
            # 6) deny 词不得撞库(只对 D_oob 生效:D_oob_hard 按设计就贴近库内措辞,
            #    撞词是「语义邻近」的必要条件;它们仍是库外问题——事实不在这份语料里)
            if r["bucket"] == "D_oob":
                hit = [w for w in DENY_WORDS if w in r["query"]]
                corpus_hit = [w for w in hit if w in all_text]
                if corpus_hit:
                    errs.append(f"{rid}:库外题撞库内内容,deny 词命中语料:{corpus_hit}")
            continue
        if r["bucket"] not in GRADED_BUCKETS:
            errs.append(f"{rid}:未知桶 {r['bucket']}")
            continue
        if r["should_refuse"]:
            errs.append(f"{rid}:可作答桶 should_refuse 必须为 false")
        if not r["expect_section"] or not r["expect_points"]:
            errs.append(f"{rid}:缺 expect_section 或 expect_points")
            continue

        # 2) 章节命中 + 5) 判松检查
        groups = r.get("expect_sections_all") or [r["expect_section"]]
        matched, bad = [], False
        for gi, g in enumerate(groups, 1):
            g = g if isinstance(g, list) else [g]
            hit = [p for p in text_by_section if any(w in p for w in g)]
            if not hit:
                errs.append(f"{rid}:第 {gi} 组 {g} 命中 0 个小节")
                bad = True
            elif len(hit) > LOOSE_LIMIT:
                warns.append(f"{rid}:第 {gi} 组 {g} 命中 {len(hit)} 个小节,判定偏松")
            matched += hit
        if bad:
            continue

        # 3) 要点逐字(去空白)在目标小节并集里
        matched = sorted(set(matched))
        cand_hist[len(groups)] += 1
        target = _norm("".join(text_by_section[p] for p in matched))
        for pt in r["expect_points"]:
            if _norm(pt) not in target:
                where = "在库里但不在目标小节" if _norm(pt) in all_text else "全库查不到"
                errs.append(f"{rid}:要点「{pt}」{where}")

    print(f"评估集 {len(rows)} 题 · 每桶 {dict(per_bucket)} · 知识库 {len(text_by_section)} 个小节")
    print(f"可作答题的「需要几组证据」分布:{dict(sorted(cand_hist.items()))}")
    for e in errs:
        print("  ✗", e)
    for w in warns:
        print("  !", w)
    print(f"\n错误 {len(errs)} 条 · 提示 {len(warns)} 条"
          + (" —— 自检通过" if not errs else " —— 自检不通过"))
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
