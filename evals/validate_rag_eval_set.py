# evals/validate_rag_eval_set.py
"""ch04 评估集结构校验:rag_eval_set.jsonl 50 题(5 桶 × 10)的机械守卫,纯 stdio,无外部依赖。

跑:PYTHONIOENCODING=utf-8 uv run python evals/validate_rag_eval_set.py
退出码:全过 0,有败 1。
断言:
1. 恰 50 行;id 唯一且 = {A01..A10, B01..B10, C01..C10, D01..D10, E01..E10}
2. bucket 五桶各 10;前四桶 expect_refusal=false 且 signals 非空;D 桶 expect_refusal=true 且 signals=[]
3. 信号存在性机械守卫:前四桶每条 signals 至少一条能在 data/knowledge/*.md 全文(去换行拼接)中
   找到子串(防笔误);D 桶每条 query 命中的 deny 词若在四文档全文中出现 → 报错(库外题撞库内内容)
4. 打印分桶统计表
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
EVAL_SET = Path(__file__).resolve().parent / "rag_eval_set.jsonl"
KNOWLEDGE_DIR = ROOT / "data" / "knowledge"

EXPECTED_IDS = {f"{letter}{n:02d}" for letter in "ABCDE" for n in range(1, 11)}
ANSWERABLE_BUCKETS = ("A_policy", "B_model", "C_colloquial", "E_multi")
OOB_BUCKET = "D_oob"
BUCKET_TITLES = {
    "A_policy": "A 政策直答",
    "B_model": "B 型号锚定",
    "C_colloquial": "C 口语换说法",
    "D_oob": "D 库外拒答",
    "E_multi": "E 跨块多跳",
}

# D 桶 deny 词表(人工核对:均不在四文档全文内;「海外」在商品FAQ 配送段出现过,不可入表)
DENY_WORDS = [
    "门店", "自提", "比特币", "手机", "平板", "代写", "论文", "国外", "跨境", "新加坡",
    "以旧换新", "回收", "殡葬", "租赁", "总部",
]


def load_corpus() -> str:
    """四文档全文去换行拼接(信号可能跨行,去换行后找子串)。"""
    parts = []
    for md in sorted(KNOWLEDGE_DIR.glob("*.md")):
        parts.append(md.read_text(encoding="utf-8"))
    return "".join(parts).replace("\r", "").replace("\n", "")


def load_cases() -> list[dict]:
    rows = []
    for lineno, line in enumerate(
        EVAL_SET.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            print(f"[FAIL] 第 {lineno} 行不是合法 JSON:{exc}")
            raise SystemExit(1) from exc
    return rows


def check_structure(cases: list[dict]) -> bool:
    """断言 1 + 2:行数/id 唯一性/五桶各 10/expect_refusal 与 signals 形状。"""
    ok = True
    if len(cases) != 50:
        print(f"[FAIL] 行数不是 50,实际 {len(cases)}")
        ok = False
    ids = [c.get("id") for c in cases]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        print(f"[FAIL] id 重复:{dup}")
        ok = False
    if set(ids) != EXPECTED_IDS:
        missing = sorted(EXPECTED_IDS - set(ids))
        extra = sorted(set(ids) - EXPECTED_IDS)
        print(f"[FAIL] id 集合不符 缺失={missing} 多余={extra}")
        ok = False

    by_bucket: dict[str, list[dict]] = {}
    for c in cases:
        by_bucket.setdefault(c.get("bucket"), []).append(c)
    for bucket in BUCKET_TITLES:
        n = len(by_bucket.get(bucket, []))
        if n != 10:
            print(f"[FAIL] 桶 {bucket} 应 10 题,实际 {n}")
            ok = False

    for c in cases:
        cid = c.get("id", "?")
        bucket = c.get("bucket")
        signals = c.get("signals")
        expect_refusal = c.get("expect_refusal")
        if bucket == OOB_BUCKET:
            if expect_refusal is not True:
                print(f"[FAIL] {cid} D 桶应 expect_refusal=true,实际 {expect_refusal!r}")
                ok = False
            if signals != []:
                print(f"[FAIL] {cid} D 桶应 signals=[],实际 {signals!r}")
                ok = False
        elif bucket in ANSWERABLE_BUCKETS:
            if expect_refusal is not False:
                print(f"[FAIL] {cid} 应答桶应 expect_refusal=false,实际 {expect_refusal!r}")
                ok = False
            if not signals:
                print(f"[FAIL] {cid} 应答桶 signals 不能为空")
                ok = False
    return ok


def check_signals(cases: list[dict], corpus: str) -> bool:
    """断言 3:应答桶至少一信号在语料中;D 桶 deny 词撞库即报错。"""
    ok = True
    for c in cases:
        cid = c["id"]
        if c["bucket"] == OOB_BUCKET:
            in_query = [w for w in DENY_WORDS if w in c["query"]]
            hit = [w for w in in_query if w in corpus]
            detail = "、".join(in_query) if in_query else "无 deny 词命中(靠语义拒答)"
            if hit:
                print(f"[FAIL] {cid} 库外题撞库内内容 query={c['query']} 撞词:{'、'.join(hit)}")
                ok = False
            else:
                print(f"[PASS] {cid} deny 词零命中 命中词表:{detail}")
            continue
        hit = next((sig for sig in c["signals"] if sig in corpus), None)
        if hit is None:
            print(f"[FAIL] {cid} signals 全部不在语料中 signals={c['signals']} query={c['query']}")
            ok = False
        else:
            print(f"[PASS] {cid} 信号[{hit}]")
    return ok


def print_bucket_stats(cases: list[dict]) -> None:
    """断言 4:分桶统计表。"""
    print("\n===== 分桶统计 =====")
    print(f"{'桶':<14}{'题数':>4}{'expect_refusal':>16}{'平均信号数':>10}")
    for bucket, title in BUCKET_TITLES.items():
        rows = [c for c in cases if c["bucket"] == bucket]
        refusal = sorted({str(c["expect_refusal"]).lower() for c in rows})
        avg_sig = sum(len(c["signals"]) for c in rows) / len(rows) if rows else 0
        print(f"{bucket + ' ' + title:<14}{len(rows):>4}{'/'.join(refusal):>16}{avg_sig:>9.1f}")
    print(f"{'合计':<14}{len(cases):>4}")


def main() -> int:
    corpus = load_corpus()
    print(f"语料:四文档去换行拼接,{len(corpus)} 字符\n")
    cases = load_cases()
    structure_ok = check_structure(cases)
    signals_ok = check_signals(cases, corpus)
    print_bucket_stats(cases)
    print(f"\n结构校验:{'PASS' if structure_ok else 'FAIL'}  信号/deny 校验:{'PASS' if signals_ok else 'FAIL'}")
    return 0 if structure_ok and signals_ok else 1


if __name__ == "__main__":
    sys.exit(main())
