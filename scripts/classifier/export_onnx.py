# scripts/classifier/export_onnx.py
"""ONNX 导出与 torch/onnxruntime 预测一致性校验。

用法: NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run --group ml python scripts/classifier/export_onnx.py
前置: data/classifier/model/(Task 9 权重 + tokenizer + threshold.json)、data/classifier/dataset/test.jsonl。
产出: data/classifier/onnx/{model.onnx,tokenizer.json,threshold.json}、data/classifier/reports/export_report.json
      (报告原子写)。
退出码: 0 = 导出成功且测试集 torch/onnxruntime 预测完全一致;非 0 = 导出失败或存在不一致。

口径:
- 包一层 `LogitsWrapper` 只回 `.logits`,用 TorchScript 导出器(`dynamo=False`)+ 静态
  `dynamic_axes`(三个输入 0/1 轴 = batch/seq,logits 0 轴 = batch),opset 17;
  torch 2.9 默认 dynamo=True,对 HF 模型走 TorchScript 路线更稳。
- **先导出到 `model.onnx.tmp`,校验通过才 `replace` 成 `model.onnx`**:serve 不读报告、
  只认 model.onnx,失败的导出绝不能落在这个路径上;失败时删 tmp、写 passed=false 报告再退出。
- 校验时**重新加载**一份 torch 参照模型:导出( tracing)可能污染进程内实例,
  不能拿导出用的那个模型当参照。
- 测试集按 batch 32 跑两侧 logits:`np.allclose(atol=1e-3)` 逐行比对;两侧各自 sigmoid
  + `inference_lib.apply_threshold`(与 serve 同一函数、同一阈值)比对二值标签;
  logits 或标签任一不一致即该行 mismatch。
- 另跑一遍**变长序列**校验(前 16 条,`padding=True` 不补齐、batch 8,批内序列长度不同):
  两侧 logits 同样 `atol=1e-3` 比对。若导出图把 seq 轴烘成静态,这一遍会失败并拦住发布。
- mismatch > 0 或变长序列校验失败 → 删 tmp、写 passed=false 报告,再非 0 退出。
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

# 脚本在 scripts/classifier/ 下直接运行时 sys.path[0] 是 scripts/classifier/,手动把仓库根加进来
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.classifier.inference_lib import apply_threshold  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data/classifier"
MODEL_DIR = DATA_DIR / "model"
ONNX_DIR = DATA_DIR / "onnx"
ONNX_PATH = ONNX_DIR / "model.onnx"
TMP_PATH = ONNX_DIR / "model.onnx.tmp"
REPORT_PATH = DATA_DIR / "reports/export_report.json"
TEST_PATH = DATA_DIR / "dataset/test.jsonl"

MAX_LENGTH = 128
BATCH_SIZE = 32
VARIABLE_BATCH_SIZE = 8
VARIABLE_ROWS = 16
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


def encode_batch(tokenizer, texts: list[str],
                 padding: str = "max_length") -> dict[str, torch.Tensor]:
    batch = tokenizer(
        texts,
        max_length=MAX_LENGTH,
        truncation=True,
        padding=padding,
        return_tensors="pt",
    )
    return {name: batch[name] for name in INPUT_NAMES}


def export_onnx(model, tokenizer, tmp_path: Path) -> Path:
    """导出到临时路径,由调用方在校验通过后 rename 成正式文件。"""
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = LogitsWrapper(model).cpu().eval()
    example = encode_batch(tokenizer, ["导出示例"])
    dynamic_axes = {name: {0: "batch", 1: "seq"} for name in INPUT_NAMES}
    dynamic_axes["logits"] = {0: "batch"}
    torch.onnx.export(
        wrapper,
        tuple(example[name] for name in INPUT_NAMES),
        str(tmp_path),
        dynamo=False,
        opset_version=OPSET,
        input_names=list(INPUT_NAMES),
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
    )
    return tmp_path


def torch_logits(model, tokenizer, texts: list[str], batch_size: int = BATCH_SIZE,
                 padding: str = "max_length") -> np.ndarray:
    """逐批 torch 前向,返回原始 logits 矩阵(不做 sigmoid)。"""
    model.eval()
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = encode_batch(tokenizer, texts[start:start + batch_size], padding)
        with torch.no_grad():
            logits = model(**batch).logits
        chunks.append(logits.float().cpu().numpy())
    return np.concatenate(chunks)


def onnx_logits(session: ort.InferenceSession, tokenizer, texts: list[str],
                batch_size: int = BATCH_SIZE,
                padding: str = "max_length") -> np.ndarray:
    """逐批 onnxruntime(CPU)前向,输入/输出与导出图同名。"""
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = encode_batch(tokenizer, texts[start:start + batch_size], padding)
        feeds = {name: batch[name].cpu().numpy() for name in INPUT_NAMES}
        chunks.append(session.run(["logits"], feeds)[0])
    return np.concatenate(chunks)


def rows_close(ref: np.ndarray, ort_out: np.ndarray) -> np.ndarray:
    """逐行判 logits 是否在容差内一致。"""
    return np.array([np.allclose(ref[i], ort_out[i], atol=ATOL)
                     for i in range(len(ref))])


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def run_checks(reference, tokenizer, session, texts: list[str],
               threshold: float) -> dict:
    """固定长度 + 变长序列两遍校验;异常也如实返回,交给调用方写失败报告。"""
    try:
        ref_logits = torch_logits(reference, tokenizer, texts)
        ort_logits = onnx_logits(session, tokenizer, texts)
        ref_pred = apply_threshold(1.0 / (1.0 + np.exp(-ref_logits)), threshold)
        ort_pred = apply_threshold(1.0 / (1.0 + np.exp(-ort_logits)), threshold)
        close_rows = rows_close(ref_logits, ort_logits)
        label_rows = np.all(ref_pred == ort_pred, axis=1)
        mismatch = int(np.count_nonzero(~(close_rows & label_rows)))

        # 变长序列再验一遍:不补齐,批内各条 seq 长度不同,seq 轴被烘死会在这里失败
        variable_texts = texts[:VARIABLE_ROWS]
        variable_batch = encode_batch(tokenizer, variable_texts, padding=True)
        variable_lengths = sorted(
            {int(mask.sum()) for mask in variable_batch["attention_mask"]})
        var_ref = torch_logits(reference, tokenizer, variable_texts,
                               VARIABLE_BATCH_SIZE, padding=True)
        var_ort = onnx_logits(session, tokenizer, variable_texts,
                              VARIABLE_BATCH_SIZE, padding=True)
        variable_mismatch = int(np.count_nonzero(~rows_close(var_ref, var_ort)))
        return {
            "mismatch": mismatch,
            "variable_mismatch": variable_mismatch,
            "variable_lengths": variable_lengths,
            "error": None,
        }
    except Exception as exc:  # ORT 对静态 seq 图直接抛 InvalidArgument
        return {
            "mismatch": None,
            "variable_mismatch": None,
            "variable_lengths": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    rows = load_jsonl(TEST_PATH)
    texts = [row["text"] for row in rows]
    threshold_payload = load_threshold()
    threshold = float(threshold_payload["threshold"])
    print(f"test = {len(texts)} 条,threshold = {threshold}(来自 model/threshold.json)")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    export_onnx(model, tokenizer, TMP_PATH)
    print(f"已导出临时文件 {TMP_PATH}({TMP_PATH.stat().st_size} bytes),opset = {OPSET}")

    # 重新加载参照模型,绝不复用刚参与导出的实例(tracing 可能改写它)
    del model
    reference = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    session = ort.InferenceSession(str(TMP_PATH), providers=["CPUExecutionProvider"])
    checks = run_checks(reference, tokenizer, session, texts, threshold)

    passed = (checks["error"] is None and checks["mismatch"] == 0
              and checks["variable_mismatch"] == 0)
    if passed:
        TMP_PATH.replace(ONNX_PATH)
        tokenizer.save_pretrained(str(ONNX_DIR))
        write_json_atomic(ONNX_DIR / "threshold.json", threshold_payload)
    else:
        TMP_PATH.unlink()

    report = {
        "ran_at": datetime.now().isoformat(timespec="seconds"),
        "checked": len(texts),
        "mismatch": checks["mismatch"],
        "passed": passed,
        "onnx_path": ONNX_PATH.relative_to(REPO_ROOT).as_posix(),
        "onnx_bytes": ONNX_PATH.stat().st_size if passed else None,
        "opset": OPSET,
    }
    write_json_atomic(REPORT_PATH, report)
    print(f"报告已写入 {REPORT_PATH}")

    if not passed:
        detail = (f"校验异常 {checks['error']}" if checks["error"] else
                  f"固定长度:torch 与 onnxruntime 有 {checks['mismatch']} 条不一致"
                  f"(logits 容差 {ATOL});变长序列 {VARIABLE_ROWS} 条中有 "
                  f"{checks['variable_mismatch']} 条不一致(logits 容差 {ATOL})")
        print(f"[fail] {detail};已删除 {TMP_PATH.name},{ONNX_PATH.name} 保持原样",
              file=sys.stderr)
        raise SystemExit(1)
    print(f"ONNX 导出并校验通过({len(texts)} 条预测完全一致;"
          f"变长序列 {VARIABLE_ROWS} 条、seq 长度 {checks['variable_lengths']} 也一致)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
