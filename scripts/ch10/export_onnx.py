# scripts/ch10/export_onnx.py
"""ch10 ONNX 导出与 torch/onnxruntime 预测一致性校验。

用法: NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run --group ml python scripts/ch10/export_onnx.py
前置: data/ch10/model/(Task 9 权重 + tokenizer + threshold.json)、data/ch10/dataset/test.jsonl。
产出: data/ch10/onnx/{model.onnx,tokenizer.json,threshold.json}、data/ch10/reports/export_report.json
      (报告原子写)。
退出码: 0 = 导出成功且测试集 torch/onnxruntime 预测完全一致;非 0 = 导出失败或存在不一致。

口径:
- 包一层 `LogitsWrapper` 只回 `.logits`,用 TorchScript 导出器(`dynamo=False`)+ 静态
  `dynamic_axes`(三个输入 0/1 轴 = batch/seq,logits 0 轴 = batch),opset 17;
  torch 2.9 默认 dynamo=True,对 HF 模型走 TorchScript 路线更稳。
- 校验时**重新加载**一份 torch 参照模型:导出( tracing)可能污染进程内实例,
  不能拿导出用的那个模型当参照。
- 测试集按 batch 32 跑两侧 logits:`np.allclose(atol=1e-3)` 逐行比对;两侧各自 sigmoid
  + `inference_lib.apply_threshold`(与 serve 同一函数、同一阈值)比对二值标签;
  logits 或标签任一不一致即该行 mismatch。mismatch > 0 时先写报告再非 0 退出。
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# 脚本在 scripts/ch10/ 下直接运行时 sys.path[0] 是 scripts/ch10/,手动把仓库根加进来
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ch10.inference_lib import apply_threshold  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data/ch10"
MODEL_DIR = DATA_DIR / "model"
ONNX_DIR = DATA_DIR / "onnx"
ONNX_PATH = ONNX_DIR / "model.onnx"
REPORT_PATH = DATA_DIR / "reports/export_report.json"
TEST_PATH = DATA_DIR / "dataset/test.jsonl"

MAX_LENGTH = 128
BATCH_SIZE = 32
OPSET = 17
INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")
ATOL = 1e-3


class LogitsWrapper(nn.Module):
    """只输出 `.logits` 的薄包装,避免 ONNX 图里带出 HF 的输出容器结构。"""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).logits


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_threshold() -> dict:
    return json.loads((MODEL_DIR / "threshold.json").read_text(encoding="utf-8"))


def encode_batch(tokenizer, texts: list[str]) -> dict[str, torch.Tensor]:
    batch = tokenizer(
        texts,
        max_length=MAX_LENGTH,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    return {name: batch[name] for name in INPUT_NAMES}


def export_onnx(model, tokenizer, onnx_dir: Path) -> Path:
    onnx_dir.mkdir(parents=True, exist_ok=True)
    wrapper = LogitsWrapper(model).cpu().eval()
    example = encode_batch(tokenizer, ["导出示例"])
    dynamic_axes = {name: {0: "batch", 1: "seq"} for name in INPUT_NAMES}
    dynamic_axes["logits"] = {0: "batch"}
    torch.onnx.export(
        wrapper,
        tuple(example[name] for name in INPUT_NAMES),
        str(onnx_dir / "model.onnx"),
        dynamo=False,
        opset_version=OPSET,
        input_names=list(INPUT_NAMES),
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
    )
    return onnx_dir / "model.onnx"


def torch_logits(model, tokenizer, texts: list[str]) -> np.ndarray:
    """逐批 torch 前向,返回原始 logits 矩阵(不做 sigmoid)。"""
    model.eval()
    chunks = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = encode_batch(tokenizer, texts[start:start + BATCH_SIZE])
        with torch.no_grad():
            logits = model(**batch).logits
        chunks.append(logits.float().cpu().numpy())
    return np.concatenate(chunks)


def onnx_logits(session: ort.InferenceSession, tokenizer,
                texts: list[str]) -> np.ndarray:
    """逐批 onnxruntime(CPU)前向,输入/输出与导出图同名。"""
    chunks = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = encode_batch(tokenizer, texts[start:start + BATCH_SIZE])
        feeds = {name: batch[name].cpu().numpy() for name in INPUT_NAMES}
        chunks.append(session.run(["logits"], feeds)[0])
    return np.concatenate(chunks)


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def main() -> int:
    rows = load_jsonl(TEST_PATH)
    texts = [row["text"] for row in rows]
    threshold_payload = load_threshold()
    threshold = float(threshold_payload["threshold"])
    print(f"test = {len(texts)} 条,threshold = {threshold}(来自 model/threshold.json)")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    export_onnx(model, tokenizer, ONNX_DIR)
    tokenizer.save_pretrained(str(ONNX_DIR))
    write_json_atomic(ONNX_DIR / "threshold.json", threshold_payload)
    print(f"已导出 {ONNX_PATH}({ONNX_PATH.stat().st_size} bytes),opset = {OPSET}")

    # 重新加载参照模型,绝不复用刚参与导出的实例(tracing 可能改写它)
    del model
    reference = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    ref_logits = torch_logits(reference, tokenizer, texts)
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    ort_logits = onnx_logits(session, tokenizer, texts)

    ref_pred = apply_threshold(1.0 / (1.0 + np.exp(-ref_logits)), threshold)
    ort_pred = apply_threshold(1.0 / (1.0 + np.exp(-ort_logits)), threshold)
    close_rows = np.array([np.allclose(ref_logits[i], ort_logits[i], atol=ATOL)
                           for i in range(len(texts))])
    label_rows = np.all(ref_pred == ort_pred, axis=1)
    mismatch = int(np.count_nonzero(~(close_rows & label_rows)))

    report = {
        "ran_at": datetime.now().isoformat(timespec="seconds"),
        "checked": len(texts),
        "mismatch": mismatch,
        "passed": mismatch == 0,
        "onnx_path": ONNX_PATH.relative_to(REPO_ROOT).as_posix(),
        "onnx_bytes": ONNX_PATH.stat().st_size,
        "opset": OPSET,
    }
    write_json_atomic(REPORT_PATH, report)
    print(f"报告已写入 {REPORT_PATH}")

    if mismatch > 0:
        print(f"[fail] torch 与 onnxruntime 有 {mismatch} 条不一致(阈值 {ATOL})",
              file=sys.stderr)
        raise SystemExit(1)
    print(f"ONNX 导出并校验通过({len(texts)} 条预测完全一致)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
