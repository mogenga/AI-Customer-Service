# app/api/routes_classifier.py
"""分类器验收面板 API(只读产物 + 试分类代理)。

设计口径(与 /api/rag-eval 同款「产物唯一真相」):
- `GET /overview` 读 `data/classifier/reports/*.json` 与 `data/classifier/dataset/*.jsonl`,原样透出并带
  `present` 标记;任何指标不在 web 层重算。产物缺失 → 该块 `present=False` + `hint`(页面画
  「还没跑过」而不是白屏,也不诱导读者把「没跑过」读成「没过线」)。
- `POST /classify` 把单句/多句转给 :8110 推理服务;服务地址经 `settings.classifier_url`。
  服务不在线 → 503 带可读提示,绝不 500,也不在这里 import torch/onnxruntime。
- 分类器是旁路:本路由只读磁盘产物与代理一次 HTTP,不写任何表,不碰主链路。

注入缝:测试经 `client` 参数注入 fake httpx client(同 create_review_router 的 vectorize 先例)。
"""
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core.config import Settings

DATA_DIR = Path("data/classifier")
REPORTS_DIR = DATA_DIR / "reports"
DATASET_DIR = DATA_DIR / "dataset"

REPORT_FILES = {
    "eval": "eval_report.json",
    "train": "train_log.json",
    "export": "export_report.json",
    "classify": "classify_run.json",
}
_HINTS = {
    "eval": "先跑:uv run --group ml python scripts/classifier/evaluate.py",
    "train": "先跑:uv run --group ml python scripts/classifier/train.py",
    "export": "先跑:uv run --group ml python scripts/classifier/export_onnx.py",
    "classify": "先跑:uv run python scripts/classifier/classify_pool.py --force",
}


def _load_report(name: str, reports_dir: Path) -> dict[str, Any]:
    """读一份报告:缺失/坏 JSON/非对象 → present=False + hint(不抛)。"""
    path = reports_dir / REPORT_FILES[name]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"present": False, "hint": _HINTS[name]}
    if not isinstance(data, dict):
        return {"present": False, "hint": _HINTS[name]}
    return {"present": True, **data}


def _count_lines(path: Path) -> int:
    try:
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    except OSError:
        return 0


def create_classifier_router(settings: Settings, *, reports_dir: Path = REPORTS_DIR,
                       dataset_dir: Path = DATASET_DIR, client=None) -> APIRouter:
    router = APIRouter(prefix="/api/classifier")

    @router.get("/overview")
    async def overview() -> dict:
        """四份报告 + 数据集规模,原样透出;缺哪块哪块 present=False。"""
        dataset = {
            "train": _count_lines(dataset_dir / "train.jsonl"),
            "val": _count_lines(dataset_dir / "val.jsonl"),
            "test": _count_lines(dataset_dir / "test.jsonl"),
        }
        return {
            "reports": {name: _load_report(name, reports_dir) for name in REPORT_FILES},
            "dataset": dataset,
            "service_url": settings.classifier_url,
        }

    class ClassifyIn(BaseModel):
        texts: list[str]

    @router.post("/classify")
    async def classify(body: ClassifyIn) -> dict:
        """代理一次 :8110/classify;服务不在线 503(旁路不许把主流程炸成 500)。"""
        if not body.texts:
            return {"results": []}
        http = client
        try:
            if http is not None:
                resp = await http.post(f"{settings.classifier_url}/classify",
                                       json={"texts": body.texts})
            else:
                import httpx
                async with httpx.AsyncClient(timeout=30) as real:
                    resp = await real.post(f"{settings.classifier_url}/classify",
                                           json={"texts": body.texts})
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001 — 旁路:统一转 503 可读提示
            raise HTTPException(
                503, f"分类器服务不可用({settings.classifier_url}):{exc};"
                     f"先起服务 uv run --group ml python scripts/classifier/serve.py") from exc

    return router
