# scripts/classifier/validate_golden.py
"""黄金样例闸:30 条手写样例逐条预标,预测标签集合 == 标准集合 才算过。

替代 TDD 的 Prompt 验证步(spec D5):通过率 ≥ 80%(24/30)放行批量预标,
否则说明 prompt 的口径还没稳,拿去做全量预标只会把噪声固化进训练集。

判定用集合相等(标签顺序无关),不做部分分——多打一个、漏打一个都算错,
因为字面铁律是「一个不多一个不少」,只有严格判定才能测出这条铁律守没守住。
调用一律 temperature=0(提取/预标必须确定性,spec §5.3 同款口径)。

用法: NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python scripts/classifier/validate_golden.py
退出码: 0 = 通过率 ≥ 80%;1 = 不达标(打印每条失败的标准 vs 预测,便于改 prompt)。
"""
import asyncio
import json
import sys
from pathlib import Path

# 脚本在 scripts/classifier/ 下直接运行时 sys.path[0] 是 scripts/classifier/,手动把仓库根加进来
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.config import get_settings  # noqa: E402
from app.core.llm import get_chat_model  # noqa: E402
from app.core.taxonomy import TOPIC_NAMES  # noqa: E402
from scripts.classifier.prelabel import prelabel_batch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_PATH = REPO_ROOT / "data/classifier/golden_samples.jsonl"
EXPECTED_COUNT = 30
PASS_MIN = 24                       # 30 × 80% = 24
CONCURRENCY = 4


def load_golden(path: Path = GOLDEN_PATH) -> list[dict]:
    """读黄金样例并自检:恰好 30 条、文本非空、标签非空且全部落在 TOPIC_NAMES 内。"""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != EXPECTED_COUNT:
        raise AssertionError(f"黄金样例必须恰好 {EXPECTED_COUNT} 条,实际 {len(rows)} 条")
    for index, row in enumerate(rows, start=1):
        labels = row.get("labels")
        if not row.get("text", "").strip():
            raise AssertionError(f"第 {index} 条文本为空:{row}")
        if not labels:
            raise AssertionError(f"第 {index} 条标签为空:{row}")
        unknown = [label for label in labels if label not in TOPIC_NAMES]
        if unknown:
            raise AssertionError(f"第 {index} 条标签越界 {unknown}:{row['text']}")
    return rows


async def run() -> int:
    rows = load_golden()
    llm = get_chat_model(get_settings(), temperature=0)
    predictions = await prelabel_batch(llm, [row["text"] for row in rows],
                                       concurrency=CONCURRENCY)

    passed = 0
    failures: list[dict] = []
    for row, predicted in zip(rows, predictions, strict=True):
        expected_set = set(row["labels"])
        predicted_set = set(predicted)
        if predicted_set == expected_set:
            passed += 1
        else:
            failures.append({"text": row["text"], "expected": row["labels"],
                             "predicted": predicted})

    print(f"\n通过 {passed}/{len(rows)},通过率 {passed / len(rows):.1%}"
          f"(门槛 {PASS_MIN}/{len(rows)} = 80.0%)")
    if failures:
        print(f"\n失败 {len(failures)} 条(标准 vs 预测):")
        for item in failures:
            print(f"  - {item['text']}\n      标准:{item['expected']}\n      预测:{item['predicted']}")
    result = "PASS" if passed >= PASS_MIN else "FAIL"
    print(f"\nRESULT: {result}")
    return 0 if passed >= PASS_MIN else 1


def main() -> None:
    sys.exit(asyncio.run(run()))


if __name__ == "__main__":
    main()
