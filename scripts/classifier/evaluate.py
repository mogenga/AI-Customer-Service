# scripts/classifier/evaluate.py
"""留出测试集评测:每类 P/R/F1/support、micro/macro、混淆矩阵与错例清单。

用法: NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run --group ml python scripts/classifier/evaluate.py
前置: data/classifier/model/(Task 9 落盘的最优权重 + threshold.json)、data/classifier/dataset/test.jsonl。
产出: data/classifier/reports/eval_report.{md,json}、data/classifier/reports/error_samples.md(均原子写)。
退出码: 0 = 三份产物落盘;非 0 = 任一步异常(不吞)。

口径:
- 单模型一次前向(sigmoid probs),二值化用 `inference_lib.apply_threshold`——与 serve 同一函数、
  同一阈值(`model/threshold.json`),评测分数即线上口径;
- 每类 P/R/F1/support 取 `precision_recall_fscore_support(average=None)`,micro/macro 同函数;
- 混淆矩阵取 `multilabel_confusion_matrix`,逐类「一对一对其余」,[[tn, fp], [fn, tp]] 四列;
- 浮点统一 round 4 位;md 与 json 由同一份四舍五入后的数值渲染,保证逐项一致;
- 错例 = 预测集合 != 标准集合的每一句(集合相等即算对,双标签同理);方向:
  只少预测 → 漏打;只多预测 → 多打;两者都有 → 错位,并逐条列出具体标签;
- 报告附语料构成(按 `corpus_labeled.jsonl` 的 origin + 补数文件反查,数据集只存 text/labels),
  以及固定的「复核结论/标注争议」文字:重跑不改口径,数字与文字同源。
"""
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import multilabel_confusion_matrix, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# 脚本在 scripts/classifier/ 下直接运行时 sys.path[0] 是 scripts/classifier/,手动把仓库根加进来
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.taxonomy import LABEL2ID, NUM_CLASSES, TOPIC_NAMES  # noqa: E402
from scripts.classifier.inference_lib import apply_threshold  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data/classifier"
MODEL_DIR = DATA_DIR / "model"
TEST_PATH = DATA_DIR / "dataset/test.jsonl"
CORPUS_PATH = DATA_DIR / "corpus_labeled.jsonl"
SUPPLEMENT_PATH = DATA_DIR / "supplement_sizefit.jsonl"
REPORTS_DIR = DATA_DIR / "reports"
MD_PATH = REPORTS_DIR / "eval_report.md"
JSON_PATH = REPORTS_DIR / "eval_report.json"
ERRORS_PATH = REPORTS_DIR / "error_samples.md"

MAX_LENGTH = 128
BATCH_SIZE = 32
LABELS = list(range(NUM_CLASSES))
DIRECTIONS = ("漏打", "多打", "错位")

# 复核结论的固定文字:第 37 行的标注争议与「待用户裁定」口径,重跑必须原样携带。
# 标准与预测都不改——看过预测再改测试集金标,与逆向工程不可区分。
DISPUTED_INDEX = 37
REVIEW_NOTES = """**标注争议(第 37 行)**:「猫窝想退了，退快弟费谁出啊？」标准 `[运费]`、预测 `[退换货, 运费]`,记为多打。
按预标 prompt 自身规则(`scripts/classifier/prelabel.py:40-41`:先表达了要退、又问运费 → 标 `[退换货, 运费]`),
模型读法站得住;语料惯例(3 条补数同型句也只标 `[运费]`)则支持标准。两种读法都有依据,
本轮**刻意不改金标**(看过预测再改测试集标准,与逆向工程不可区分);标准与预测均保持提交原样,
评测数字不变。

**错例人工复核:待用户裁定。**"""
DISPUTED_ROW_NOTE = """- 标注争议:本行标准 `[运费]`、预测 `[退换货, 运费]`,记为多打。按预标 prompt 自身规则
  (`scripts/classifier/prelabel.py:40-41`:先表达了要退、又问运费 → 标 `[退换货, 运费]`),模型读法站得住;
  语料惯例(3 条补数同型句也只标 `[运费]`)支持标准。两种读法都有依据,**本轮刻意不改金标**
  (看过预测再改测试集标准,与逆向工程不可区分),标准与预测保持提交原样。"""


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_threshold() -> dict:
    return json.loads((MODEL_DIR / "threshold.json").read_text(encoding="utf-8"))


def corpus_composition() -> dict[str, Counter]:
    """按 origin 统计 train/val/test 的语料构成。

    数据集只存 `{text,labels}`,origin 需反查:`corpus_labeled.jsonl` 里有的按 pool/simulated 记;
    补数文件里有的记 supplement(补数只进 train);其余(只在 train 出现)即增强变体。
    """
    corpus_origin = {row["text"]: row.get("origin", "")
                     for row in load_jsonl(CORPUS_PATH)}
    supplement = ({row["text"] for row in load_jsonl(SUPPLEMENT_PATH)}
                  if SUPPLEMENT_PATH.is_file() else set())
    known = {"pool", "simulated"}
    composition: dict[str, Counter] = {}
    for split in ("train", "val", "test"):
        counts: Counter = Counter()
        for row in load_jsonl(DATA_DIR / "dataset" / f"{split}.jsonl"):
            text = row["text"]
            if corpus_origin.get(text) in known:
                counts[corpus_origin[text]] += 1
            elif text in supplement:
                counts["supplement"] += 1
            else:
                counts["augmented"] += 1
        composition[split] = counts
    return composition


def render_composition(composition: dict[str, Counter]) -> list[str]:
    """渲染语料构成段:三份各自的 origin 分布 + 合成占比与泛化提示(spec §9 要求)。"""
    lines = ["", "## 语料构成", ""]
    for split in ("train", "val", "test"):
        counts = composition[split]
        total = sum(counts.values())
        parts = " + ".join(f"{name} {counts.get(name, 0)}"
                           for name in ("pool", "simulated", "augmented", "supplement")
                           if counts.get(name, 0))
        lines.append(f"- {split}:{total} = {parts}")
    test_counts = composition["test"]
    test_total = sum(test_counts.values())
    synthetic = test_counts.get("simulated", 0)
    share = synthetic / test_total if test_total else 0.0
    lines += [
        "",
        f"测试集约 {share:.0%} 为与预标同源的 LLM 合成样本;该 F1 是合成同分布上的分数,"
        "不能当作线上泛化能力。",
    ]
    return lines


def multi_hot(rows: list[dict]) -> np.ndarray:
    labels = np.zeros((len(rows), NUM_CLASSES), dtype=np.int64)
    for i, row in enumerate(rows):
        for name in row["labels"]:
            labels[i, LABEL2ID[name]] = 1
    return labels


def predict_probs(model, tokenizer, texts: list[str], device) -> np.ndarray:
    """逐批前向,返回 sigmoid 概率矩阵 `(n, 17)`。"""
    model.eval()
    probs = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = tokenizer(
            texts[start:start + BATCH_SIZE],
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            logits = model(**batch).logits
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(probs)


def ordered(names: set[str]) -> list[str]:
    """按权威类目顺序输出标签。"""
    return [name for name in TOPIC_NAMES if name in names]


def error_direction(missed: list[str], extra: list[str]) -> str:
    if missed and extra:
        return "错位"
    return "漏打" if missed else "多打"


def collect_errors(rows: list[dict], gold: np.ndarray, pred: np.ndarray) -> list[dict]:
    errors = []
    for i, row in enumerate(rows):
        gold_set = {TOPIC_NAMES[j] for j in np.flatnonzero(gold[i])}
        pred_set = {TOPIC_NAMES[j] for j in np.flatnonzero(pred[i])}
        if gold_set == pred_set:
            continue
        missed = ordered(gold_set - pred_set)
        extra = ordered(pred_set - gold_set)
        errors.append({
            "index": i + 1,
            "text": row["text"],
            "gold": ordered(gold_set),
            "pred": ordered(pred_set),
            "missed": missed,
            "extra": extra,
            "direction": error_direction(missed, extra),
        })
    return errors


def build_report(rows: list[dict], gold: np.ndarray, pred: np.ndarray,
                 threshold: float) -> dict:
    per_p, per_r, per_f1, support = precision_recall_fscore_support(
        gold, pred, labels=LABELS, average=None, zero_division=0)
    micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(
        gold, pred, average="micro", zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        gold, pred, average="macro", zero_division=0)
    matrix = multilabel_confusion_matrix(gold, pred, labels=LABELS)

    classes = []
    for i, name in enumerate(TOPIC_NAMES):
        tn, fp, fn, tp = (int(value) for value in matrix[i].ravel())
        classes.append({
            "name": name,
            "p": round(float(per_p[i]), 4),
            "r": round(float(per_r[i]), 4),
            "f1": round(float(per_f1[i]), 4),
            "support": int(support[i]),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        })

    return {
        "ran_at": datetime.now().isoformat(timespec="seconds"),
        "test_size": len(rows),
        "threshold": round(float(threshold), 4),
        "micro": {
            "p": round(float(micro_p), 4),
            "r": round(float(micro_r), 4),
            "f1": round(float(micro_f1), 4),
        },
        "macro": {
            "p": round(float(macro_p), 4),
            "r": round(float(macro_r), 4),
            "f1": round(float(macro_f1), 4),
        },
        "classes": classes,
        "errors": collect_errors(rows, gold, pred),
    }


def render_markdown(report: dict, device: str, val_micro_f1: float,
                    fallback_rows: int, composition: dict[str, Counter]) -> str:
    counts = Counter(error["direction"] for error in report["errors"])
    lines = [
        "# 测试集评测报告",
        "",
        f"- 评测时间:{report['ran_at']}",
        f"- 测试集:`data/classifier/dataset/test.jsonl`,{report['test_size']} 条",
        f"- 阈值:{report['threshold']}(来自 `data/classifier/model/threshold.json`,"
        "预测用 `inference_lib.apply_threshold`)",
        f"- 设备:{device}",
        "",
        "## 汇总",
        "",
        "| 口径 | Precision | Recall | F1 |",
        "|---|---:|---:|---:|",
        f"| micro | {report['micro']['p']:.4f} | {report['micro']['r']:.4f} | "
        f"{report['micro']['f1']:.4f} |",
        f"| macro | {report['macro']['p']:.4f} | {report['macro']['r']:.4f} | "
        f"{report['macro']['f1']:.4f} |",
        "",
        "### 口径说明",
        "",
        f"- val micro-F1 {val_micro_f1:.4f} 来自训练期阈值扫描:原始 `probs >= t`、"
        "不套空标签兜底;",
        f"- test micro-F1 {report['micro']['f1']:.4f} 是线上口径:"
        "`apply_threshold`(过线即命中 + 全不过线取 argmax 兜底);",
        f"- 本次测试集上兜底从未触发(全不过线的行数为 {fallback_rows}),所以两数差异来自"
        " val/test 数据差异,不是兜底造成的口径差。",
    ]
    lines += render_composition(composition)
    lines += [
        "",
        "## 每类指标",
        "",
        "| 类目 | Precision | Recall | F1 | support |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in report["classes"]:
        lines.append(f"| {item['name']} | {item['p']:.4f} | {item['r']:.4f} | "
                     f"{item['f1']:.4f} | {item['support']} |")
    lines += [
        "",
        "## 混淆矩阵",
        "",
        "多标签下逐类按「属于/不属于该类」二分化计数:TP = 标准与预测都打,"
        "FP = 只预测打(多打),FN = 只标准打(漏打),TN = 两边都没打。",
        "",
        "| 类目 | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in report["classes"]:
        lines.append(f"| {item['name']} | {item['tn']} | {item['fp']} | "
                     f"{item['fn']} | {item['tp']} |")
    lines += [
        "",
        "## 复核结论",
        "",
        f"错例 {len(report['errors'])} 条:漏打 {counts.get('漏打', 0)} / "
        f"多打 {counts.get('多打', 0)} / 错位 {counts.get('错位', 0)},"
        "逐条清单见 `data/classifier/reports/error_samples.md`。",
        "",
        REVIEW_NOTES,
        "",
    ]
    return "\n".join(lines)


def render_error_markdown(report: dict) -> str:
    errors = report["errors"]
    counts = Counter(error["direction"] for error in errors)
    lines = [
        "# 测试集错例清单",
        "",
        "**错例人工复核:待用户裁定。**",
        "",
        f"- 评测时间:{report['ran_at']}",
        f"- 测试集:{report['test_size']} 条;阈值:{report['threshold']}",
        f"- 判错:{len(errors)} 条(漏打 {counts.get('漏打', 0)} / "
        f"多打 {counts.get('多打', 0)} / 错位 {counts.get('错位', 0)})",
        "- 方向:**漏打** = 标准有、预测没有;**多打** = 预测有、标准没有;"
        "**错位** = 标准与预测各打各的(漏打与多打同时出现)。",
        "- 复核口径:逐条判断是模型该学会没学会,还是标准标签本身有毛病(漏标/多标/边界归错类)。",
        "",
    ]
    if not errors:
        lines += ["无错例:预测集合与标准集合逐条一致。", ""]
        return "\n".join(lines)

    for direction in DIRECTIONS:
        group = [error for error in errors if error["direction"] == direction]
        if not group:
            continue
        lines += [f"## {direction}({len(group)} 条)", ""]
        for error in group:
            detail = []
            if error["missed"]:
                detail.append(f"漏打 {'、'.join(error['missed'])}")
            if error["extra"]:
                detail.append(f"多打 {'、'.join(error['extra'])}")
            lines += [
                f"### 第 {error['index']} 行",
                "",
                f"- 句子:{error['text']}",
                f"- 标准:{'、'.join(error['gold'])}",
                f"- 预测:{'、'.join(error['pred'])}",
                f"- 标签差异:{';'.join(detail)}",
                "",
            ]
            if error["index"] == DISPUTED_INDEX:
                lines += [DISPUTED_ROW_NOTE, ""]
    return "\n".join(lines)


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8", newline="\n")
    tmp.replace(path)


def print_summary(report: dict) -> None:
    print(f"\nmicro: P = {report['micro']['p']:.4f}  R = {report['micro']['r']:.4f}  "
          f"F1 = {report['micro']['f1']:.4f}")
    print(f"macro: P = {report['macro']['p']:.4f}  R = {report['macro']['r']:.4f}  "
          f"F1 = {report['macro']['f1']:.4f}")
    print("\n类目     | Precision | Recall | F1     | support")
    print("---------+-----------+--------+--------+--------")
    for item in report["classes"]:
        print(f"{item['name']:<8} | {item['p']:>9.4f} | {item['r']:>6.4f} | "
              f"{item['f1']:>6.4f} | {item['support']:>7}")
    counts = Counter(error["direction"] for error in report["errors"])
    print(f"\n错例 = {len(report['errors'])} 条"
          f"(漏打 {counts.get('漏打', 0)} / 多打 {counts.get('多打', 0)} / "
          f"错位 {counts.get('错位', 0)})")


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_label = (f"cuda({torch.cuda.get_device_name(0)})"
                    if device.type == "cuda" else "cpu")
    print(f"device = {device_label}")

    rows = load_jsonl(TEST_PATH)
    threshold_payload = load_threshold()
    threshold = float(threshold_payload["threshold"])
    val_micro_f1 = float(threshold_payload["val_micro_f1"])
    print(f"test = {len(rows)} 条,threshold = {threshold}(来自 model/threshold.json)")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR)).to(device)

    probs = predict_probs(model, tokenizer, [row["text"] for row in rows], device)
    fallback_rows = int(np.count_nonzero((probs >= threshold).sum(axis=1) == 0))
    pred = apply_threshold(probs, threshold)
    gold = multi_hot(rows)
    report = build_report(rows, gold, pred, threshold)

    composition = corpus_composition()
    print_summary(report)
    print(f"全不过线(apply_threshold 兜底触发)的行数 = {fallback_rows}")
    for split, counts in composition.items():
        print(f"{split} 语料构成:{dict(counts)}")

    write_json_atomic(JSON_PATH, report)
    write_text_atomic(MD_PATH, render_markdown(report, device_label, val_micro_f1,
                                               fallback_rows, composition))
    write_text_atomic(ERRORS_PATH, render_error_markdown(report))
    print(f"\n产物:{MD_PATH}")
    print(f"      {JSON_PATH}")
    print(f"      {ERRORS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
