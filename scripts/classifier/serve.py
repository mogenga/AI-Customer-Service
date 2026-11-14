# scripts/classifier/serve.py
"""主题分类轻推理服务:GET /healthz 探活 + POST /classify 多标签分类,监听 127.0.0.1:8110。

用法: NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run --group ml python scripts/classifier/serve.py
前置: data/classifier/onnx/{model.onnx,tokenizer.json,threshold.json}(Task 12 导出产物)。
起停: 前台阻塞运行,日志打到控制台;Ctrl+C 停止,或 taskkill /PID <pid> /T /F。
      探活 GET /healthz;分类 POST /classify,body {"texts": ["..."]}。

口径:
- 运行时只依赖 onnxruntime + tokenizers + fastapi/uvicorn(+numpy),**不 import torch /
  transformers**;类目表 import `app.core.taxonomy.TOPIC_NAMES`,不手抄 17 类名。
- model.onnx 与 tokenizer.json 在 module 加载时建好会话/分词器,请求内只做 encode +
  session.run;任一文件缺失启动即抛 FileNotFoundError 并带完整路径,不做静默降级。
- tokenizer 显式 `enable_truncation(max_length=128)`、`enable_padding(pad_id=0, pad_token="[PAD]")`,
  与训练/导出一致;三个 int64 输入取自 Encoding 的 ids / attention_mask / type_ids。
- sigmoid 后走 `inference_lib.apply_threshold`(与 evaluate/export 同一函数,阈值读
  onnx/threshold.json),labels 取命中的 TOPIC_NAMES;scores 全 17 类、round 4 位。
- 空 texts 回 {"results": []},不进分词器(encode_batch([]) 无定义行为)。
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from tokenizers import Tokenizer

# 脚本在 scripts/classifier/ 下直接运行时 sys.path[0] 是 scripts/classifier/,手动把仓库根加进来
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.taxonomy import TOPIC_NAMES  # noqa: E402
from scripts.classifier.inference_lib import apply_threshold  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
ONNX_DIR = REPO_ROOT / "data/classifier/onnx"
MODEL_PATH = ONNX_DIR / "model.onnx"
TOKENIZER_PATH = ONNX_DIR / "tokenizer.json"
THRESHOLD_PATH = ONNX_DIR / "threshold.json"

MAX_LENGTH = 128
HOST = "127.0.0.1"
PORT = 8110


def require_file(path: Path) -> Path:
    """缺产物时启动即报错,错误信息带完整路径,不静默降级。"""
    if not path.is_file():
        raise FileNotFoundError(
            f"缺少推理所需文件:{path};"
            "先跑 uv run --group ml python scripts/classifier/export_onnx.py 生成 data/classifier/onnx/"
        )
    return path


tokenizer = Tokenizer.from_file(str(require_file(TOKENIZER_PATH)))
tokenizer.enable_truncation(max_length=MAX_LENGTH)
tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
session = ort.InferenceSession(str(require_file(MODEL_PATH)),
                               providers=["CPUExecutionProvider"])
threshold = float(
    json.loads(require_file(THRESHOLD_PATH).read_text(encoding="utf-8"))["threshold"])

app = FastAPI(title="topic classifier")


def classify(texts: list[str]) -> list[dict]:
    """一批文本 → 每条 `{"labels": [...], "scores": {17 类: 概率}}`;空输入回空列表。"""
    if not texts:
        return []
    encodings = tokenizer.encode_batch(texts)
    feeds = {
        "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
        "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
        "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
    }
    logits = session.run(["logits"], feeds)[0]
    probs = 1.0 / (1.0 + np.exp(-logits))
    binary = apply_threshold(probs, threshold)
    return [
        {
            "labels": [name for name, hit in zip(TOPIC_NAMES, row_binary) if hit],
            "scores": {name: round(float(value), 4)
                       for name, value in zip(TOPIC_NAMES, row_probs)},
        }
        for row_probs, row_binary in zip(probs, binary)
    ]


class ClassifyRequest(BaseModel):
    texts: list[str]


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.post("/classify")
def classify_endpoint(request: ClassifyRequest) -> dict:
    return {"results": classify(request.texts)}


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
