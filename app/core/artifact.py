# app/core/artifact.py
"""评估产物唯一真相:data/rag_eval.json。评估脚本写,API 只读;原子写防半截文件。

present 语义:文件缺失或 JSON 解析失败 → present=False(API 回 hint,页面「去跑一次」);
generation=null 是合法半份(裁判上游挂),present=True + 生成段「本次未完成」。

路径相对 CWD:脚本/服务都约定在仓库根启动(make eval-rag / uvicorn),与 data/knowledge
材料目录同一取径。tmp+replace 原子写:同目录临时文件写完即 rename,读者永远只见整份
旧产物或整份新产物,不见半截;写前 mkdir(parents) 兜 data/ 未建。
"""
import json
from pathlib import Path

__all__ = ["RAG_EVAL_PATH", "load_rag_eval", "write_rag_eval_atomic"]

RAG_EVAL_PATH = Path("data/rag_eval.json")

_NOT_PRESENT_HINT = "评估产物不存在或已损坏,先跑一次:make eval-rag"


def load_rag_eval(path: Path = RAG_EVAL_PATH) -> dict:
    """读产物加 present 包装;缺失/坏 JSON/JSON 不是对象 → present=False + hint。

    「JSON 不是对象」与解析失败同途:数组/标量会让 `**data` 在调用方炸 TypeError,
    产物只可能是 write_rag_eval_atomic 写的对象,其余形态按损坏处理(T17 API 免刻防御)。
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"present": False, "hint": _NOT_PRESENT_HINT}
    if not isinstance(data, dict):
        return {"present": False, "hint": _NOT_PRESENT_HINT}
    return {"present": True, **data}


def write_rag_eval_atomic(data: dict, path: Path = RAG_EVAL_PATH) -> None:
    """tmp 落盘 → replace 原子覆盖(ensure_ascii=False 保中文可读,indent=2 利 diff)。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
