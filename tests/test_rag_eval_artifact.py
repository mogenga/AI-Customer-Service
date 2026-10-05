# tests/test_rag_eval_artifact.py
"""rag_eval.json 唯一真相助手:原子写/缺失/坏 JSON→present=False;generation=null 是合法半份。

全部走 tmp_path,零 IO 出仓库目录;形态按计划钉死(计划骨架四用例 + 三枚加固钉:
非对象 JSON/覆盖写/父目录自建)。
"""
import json

from app.core.artifact import load_rag_eval, write_rag_eval_atomic

# generation=null 的半份形态(生成段异常产物):meta/retrieval/kpis 在、generation 缺席
_PARTIAL = {"meta": {"eval_set_count": 50, "chunk_count": 13},
            "retrieval": {"dense": {}}, "generation": None,
            "kpis": {"best_mrr": 0.9, "best_mrr_strategy": "hybrid_rerank"}}


def test_load_missing_returns_not_present(tmp_path):
    out = load_rag_eval(tmp_path / "rag_eval.json")
    assert out["present"] is False
    assert "make eval-rag" in out["hint"]   # API 回 hint,页面「去跑一次」


def test_load_corrupt_json_returns_not_present(tmp_path):
    p = tmp_path / "rag_eval.json"
    p.write_text("{", encoding="utf-8")     # 半个 "{":进程被杀留下的半截文件形态
    out = load_rag_eval(p)
    assert out["present"] is False
    assert "make eval-rag" in out["hint"]


def test_load_non_object_json_returns_not_present(tmp_path):
    """JSON 合法但不是对象(如被手滑写成数组)→ 与损坏同途,不让 **data 在路由层炸 TypeError。"""
    p = tmp_path / "rag_eval.json"
    p.write_text("[1, 2]", encoding="utf-8")
    assert load_rag_eval(p)["present"] is False


def test_atomic_write_no_partial_file(tmp_path):
    p = tmp_path / "rag_eval.json"
    write_rag_eval_atomic(_PARTIAL, p)
    assert json.loads(p.read_text(encoding="utf-8")) == _PARTIAL   # round-trip 无损
    assert list(tmp_path.iterdir()) == [p]                          # 写后目录无 .tmp 残留


def test_atomic_write_overwrites_previous_artifact(tmp_path):
    """重跑覆盖旧产物:报告只会有一份真相,不留新旧拼接的半截尾巴。"""
    p = tmp_path / "rag_eval.json"
    write_rag_eval_atomic({"meta": {"round": 1}}, p)
    write_rag_eval_atomic(_PARTIAL, p)
    assert json.loads(p.read_text(encoding="utf-8")) == _PARTIAL
    assert list(tmp_path.iterdir()) == [p]


def test_atomic_write_creates_missing_parent_dirs(tmp_path):
    p = tmp_path / "data" / "rag_eval.json"
    write_rag_eval_atomic(_PARTIAL, p)
    assert load_rag_eval(p)["present"] is True


def test_load_partial_artifact_flags_generation_null(tmp_path):
    p = tmp_path / "rag_eval.json"
    write_rag_eval_atomic(_PARTIAL, p)      # generation=null 是合法半份(裁判上游挂)
    out = load_rag_eval(p)
    assert out["present"] is True           # present=True + 生成段「本次未完成」由页面判
    assert out["generation"] is None
    assert out["kpis"]["best_mrr"] == 0.9   # 其余字段原样透出,API 只读不重算
