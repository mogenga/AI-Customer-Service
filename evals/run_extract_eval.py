# evals/run_extract_eval.py
"""真模型跑标注样例集,按字段统计正确率。验收线:单字段正确率 ≥ 0.9(spec §7.2)。

匹配口径(T6 质量评审定):order_id / issue_type 精确比对;expected_solution 允许合理复述 ——
归一化(去空白/标点、转小写)后双向包含,或字符二元组 Jaccard ≥ 0.5 视为命中;期望为 null 时须确实为 null。
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.services.extraction_service import ExtractionService

THRESHOLD = 0.9


def _norm(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", s).lower()


def _field_match(field: str, actual, expected) -> bool:
    if field != "expected_solution":
        return actual == expected
    if expected is None:
        return actual is None
    if actual is None:
        return False
    a, e = _norm(actual), _norm(expected)
    if not a or not e:
        return actual == expected
    if e in a or a in e:
        return True
    sa = {a[i:i + 2] for i in range(len(a) - 1)}
    se = {e[i:i + 2] for i in range(len(e) - 1)}
    if not sa or not se:
        return a == e
    return len(sa & se) / len(sa | se) >= 0.5


def main() -> int:
    cases = [
        json.loads(line)
        for line in Path(__file__).parent.joinpath("extract_cases.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    service = ExtractionService(llm=None, settings=get_settings())
    fields = ["order_id", "issue_type", "expected_solution"]
    hits = {f: 0 for f in fields}
    fails: list[str] = []

    for i, case in enumerate(cases, 1):
        try:
            got = service.extract(case["text"])
            actual = {
                "order_id": got.order_id,
                "issue_type": got.issue_type.value,
                "expected_solution": got.expected_solution,
            }
        except Exception as exc:  # 单条失败记全错,不中断
            actual = {"error": str(exc)}
        row_ok = {}
        for f in fields:
            ok = _field_match(f, actual.get(f), case[f])
            row_ok[f] = ok
            hits[f] += ok
            if not ok:
                fails.append(f"#{i} [{f}] 期望={case[f]!r} 实际={actual.get(f)!r} | {case['text'][:30]}")
        status = "PASS" if all(row_ok.values()) else "FAIL"
        print(f"#{i:>2} {status} {json.dumps(actual, ensure_ascii=False)}")

    print("\n── 按字段正确率 ──")
    passed = True
    for f in fields:
        rate = hits[f] / len(cases)
        flag = "OK" if rate >= THRESHOLD else "NG"
        if rate < THRESHOLD:
            passed = False
        print(f"{f}: {hits[f]}/{len(cases)} = {rate:.0%} [{flag}]")
    if fails:
        print("\n── 失败明细 ──")
        print("\n".join(fails))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
