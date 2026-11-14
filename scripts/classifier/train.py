# scripts/classifier/train.py
"""全参微调:hfl/chinese-roberta-wwm-ext → 17 类多标签主题分类器。

用法: NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run --group ml python scripts/classifier/train.py
前置: data/classifier/dataset/{train,val}.jsonl 已由 build_dataset.py 产出;基座权重已在 HF 本地缓存。
产出: data/classifier/model/{config.json,model.safetensors,tokenizer*,threshold.json}、
      data/classifier/reports/train_log.json、data/classifier/checkpoints/checkpoint-*(运行期,可删)。
退出码: 0 = 权重/tokenizer/阈值/训练日志全部落盘且阈值扫描自洽;非 0 = 任一步异常(不吞)。

口径(spec D8 + §8 阈值扫描裁定):
- 17 维 sigmoid + BCEWithLogitsLoss(`problem_type="multi_label_classification"`),全参更新;
  标签编码成 float 多热向量(BCE 要求 float),max_length=128。
- 每 epoch 在 val 上按 sigmoid ≥ 0.5 算 micro/macro-F1;以 micro_f1 选最优权重、
  EarlyStoppingCallback(patience=2) 早停;`load_best_model_at_end` 训完回填最优权重。
- 训完**重新加载**落盘的最优权重,在 val 上扫 0.30–0.70 步进 0.05:直接按 `probs >= t`
  算 micro-F1,**不套 apply_threshold 的空标签兜底**(兜底会虚抬低阈值段);严格更高才换,
  平手取更小阈值。胜出阈值写 model/threshold.json,九个候选线同时写进 train_log.json。
- train_log.json 的 `loss` 是逐 epoch 训练损失:step 日志(logging_steps=20,每行是该窗口内
  的平均 loss)按 `ceil(epoch)` 归并到所属 epoch 再求均值;eval_* 取该 epoch 的验证集指标。
"""
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    EvalPrediction,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

# 脚本在 scripts/classifier/ 下直接运行时 sys.path[0] 是 scripts/classifier/,手动把仓库根加进来
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.taxonomy import ID2LABEL, LABEL2ID, NUM_CLASSES  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data/classifier"
DATASET_DIR = DATA_DIR / "dataset"
MODEL_DIR = DATA_DIR / "model"
REPORTS_DIR = DATA_DIR / "reports"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"

BASE_MODEL = "hfl/chinese-roberta-wwm-ext"
MAX_LENGTH = 128
EVAL_THRESHOLD = 0.5           # 训练期选最优权重用的固定阈值
SCAN_THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(9)]  # 0.30 … 0.70


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def multi_hot(rows: list[dict]) -> np.ndarray:
    labels = np.zeros((len(rows), NUM_CLASSES), dtype=np.int64)
    for i, row in enumerate(rows):
        for name in row["labels"]:
            labels[i, LABEL2ID[name]] = 1
    return labels


def encode_rows(rows: list[dict], tokenizer) -> list[dict]:
    """文本 → token 特征 + float 多热标签;定长 padding 供 default_data_collator 直接 stack。"""
    encoded = []
    for row in rows:
        item = tokenizer(
            row["text"],
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
        )
        labels = [0.0] * NUM_CLASSES
        for name in row["labels"]:
            labels[LABEL2ID[name]] = 1.0
        item["labels"] = labels
        encoded.append(item)
    return encoded


def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
    probs = 1.0 / (1.0 + np.exp(-eval_pred.predictions))
    preds = (probs >= EVAL_THRESHOLD).astype(int)
    labels = eval_pred.label_ids.astype(int)
    return {
        "micro_f1": float(f1_score(labels, preds, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def predict_probs(model, tokenizer, rows: list[dict], device, batch_size: int = 64):
    """对 rows 逐批前向,返回 (sigmoid probs, 多热标签)。"""
    model.eval()
    model.to(device)
    probs = []
    for start in range(0, len(rows), batch_size):
        batch = tokenizer(
            [row["text"] for row in rows[start:start + batch_size]],
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            logits = model(**batch).logits
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(probs), multi_hot(rows)


def scan_thresholds(probs: np.ndarray, labels: np.ndarray):
    """按原始 `probs >= t` 扫 micro-F1;严格更高才换,平手保留更小阈值。"""
    scan: list[dict] = []
    best_threshold, best_f1 = SCAN_THRESHOLDS[0], -1.0
    for threshold in SCAN_THRESHOLDS:
        f1 = float(f1_score(labels, (probs >= threshold).astype(int),
                            average="micro", zero_division=0))
        scan.append({"threshold": round(threshold, 4), "micro_f1": round(f1, 4)})
        if f1 > best_f1:
            best_threshold, best_f1 = threshold, f1
    return scan, best_threshold, best_f1


def epoch_rows(log_history: list[dict]) -> list[dict]:
    """训练历史 → 逐 epoch 表;loss 为该 epoch 内 step 日志的均值。"""
    losses: dict[int, list[float]] = {}
    evals: dict[int, dict] = {}
    for entry in log_history:
        if "loss" in entry and "epoch" in entry:
            # step 日志的 epoch 是小数(如 2.04),-1e-9 防 1.0 被 ceil 成 2
            epoch = math.ceil(entry["epoch"] - 1e-9)
            losses.setdefault(epoch, []).append(float(entry["loss"]))
        if "eval_micro_f1" in entry:
            evals[int(round(entry["epoch"]))] = entry

    rows = []
    for epoch in sorted(evals):
        epoch_losses = losses.get(epoch, [])
        rows.append({
            "epoch": epoch,
            "loss": round(sum(epoch_losses) / len(epoch_losses), 4) if epoch_losses else None,
            "eval_micro_f1": round(float(evals[epoch]["eval_micro_f1"]), 4),
            "eval_macro_f1": round(float(evals[epoch]["eval_macro_f1"]), 4),
        })
    return rows


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def print_epoch_table(epochs: list[dict]) -> None:
    print("\nepoch | loss   | val micro-F1 | val macro-F1")
    print("------+--------+--------------+-------------")
    for row in epochs:
        print(f"{row['epoch']:>5} | {row['loss']!s:>6} | {row['eval_micro_f1']:>12} | "
              f"{row['eval_macro_f1']:>12}")


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_rows = load_jsonl(DATASET_DIR / "train.jsonl")
    val_rows = load_jsonl(DATASET_DIR / "val.jsonl")
    print(f"train = {len(train_rows)} 条,val = {len(val_rows)} 条,类目数 = {NUM_CLASSES}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=NUM_CLASSES,
        problem_type="multi_label_classification",
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    train_dataset = encode_rows(train_rows, tokenizer)
    val_dataset = encode_rows(val_rows, tokenizer)

    training_args = TrainingArguments(
        output_dir=str(CHECKPOINTS_DIR),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="micro_f1",
        greater_is_better=True,
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        num_train_epochs=8,
        weight_decay=0.01,
        logging_steps=20,
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()

    log_history = list(trainer.state.log_history)
    final_epochs_run = int(round(trainer.state.epoch))
    epochs = epoch_rows(log_history)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))
    print(f"\n权重与 tokenizer 已写入 {MODEL_DIR}")

    # 腾出训练占用的显存后再加载落盘产物扫阈值:既算阈值,也顺带证明保存的文件可独立加载
    del trainer, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    best_model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR)).to(device)
    probs, val_labels = predict_probs(best_model, tokenizer, val_rows, device)
    scan, best_threshold, best_f1 = scan_thresholds(probs, val_labels)

    best_val_micro_f1 = max(row["eval_micro_f1"] for row in epochs)
    early_stopped_at_epoch = (
        final_epochs_run if final_epochs_run < int(training_args.num_train_epochs) else None
    )

    write_json_atomic(MODEL_DIR / "threshold.json", {
        "threshold": round(float(best_threshold), 4),
        "val_micro_f1": round(float(best_f1), 4),
    })
    write_json_atomic(REPORTS_DIR / "train_log.json", {
        "epochs": epochs,
        "best_val_micro_f1": round(float(best_val_micro_f1), 4),
        "early_stopped_at_epoch": early_stopped_at_epoch,
        "threshold_scan": scan,
        "best_threshold": round(float(best_threshold), 4),
        "final_epochs_run": final_epochs_run,
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "device": str(device),
    })

    print_epoch_table(epochs)
    print("\nthreshold | val micro-F1")
    for item in scan:
        print(f"{item['threshold']:>9} | {item['micro_f1']}")
    print(f"\n最优阈值 = {best_threshold}(val micro-F1 = {round(float(best_f1), 4)})")
    print(f"训练期最优 val micro-F1 = {best_val_micro_f1} @ 阈值 {EVAL_THRESHOLD}")
    print(f"实际跑 {final_epochs_run} 个 epoch"
          + (f"(早停于第 {early_stopped_at_epoch} epoch)" if early_stopped_at_epoch else "(跑满)"))

    at_half = next(item["micro_f1"] for item in scan if item["threshold"] == EVAL_THRESHOLD)
    if abs(at_half - best_val_micro_f1) > 1e-4:
        print(f"[warn] 重新加载的模型在阈值 0.5 上为 {at_half},与训练期最优 "
              f"{best_val_micro_f1} 不一致,请核对最优权重回填")
    return 0


if __name__ == "__main__":
    sys.exit(main())
