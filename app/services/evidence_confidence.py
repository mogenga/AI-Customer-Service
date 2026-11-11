# app/services/evidence_confidence.py
"""ch09 证据置信度纯函数 + 落池召回快照(无 IO/DB/LLM,单测直调)。

置信度按 spec D10 四分项加权归一到 0-1:

    s1, s2 = Top1/Top2 精排分数(按排名键 n 取;不足补 0)
    n_eff  = 分数 ≥ VALID_SCORE_FLOOR 的证据条数(VALID_SCORE_FLOOR = 0.3)
    margin = clip01(s1 − s2)                    # 绝对分差:断崖式领先 vs 一堆似是而非
    confidence = 0.5*clip01(s1) + 0.25*min(n_eff/3, 1) + 0.25*margin

证据数组是检索工具出参的首尾交错序(`_format_results`,位置 ≠ 排名),故 top1/top2
只能按 n 选;缺 n 的通用 fake 按排名 0 兜底(稳定排序保留原数组序,与 cap_evidence
同款约定)。非 dict 条目与非法 score 整条跳过:坏条目若按 0 分参与排序会挤掉真 top1。
权重与有效线是设计常量,不进 Settings——评估集校准的是阈值,不是权重。

snapshot_evidence 给三个落池入口共用:按 n 升序取前 limit 条,只留审核页要看的
六字段;输入为空返回 None(落库 SQL NULL,语义 = 那一轮没走检索)。字段用 .get
带默认值:快照是 best-effort 旁路,半条缺字段的证据不该炸掉拒答主流程。
"""
import math

VALID_SCORE_FLOOR = 0.3   # 有效证据线:分数低于此不计入 n_eff
VALID_COUNT_CAP = 3       # 有效条数归一封顶:3 条及以上算满分
GATE_WEIGHTS = (0.5, 0.25, 0.25)   # s1, 有效条数, 分差

_SNAPSHOT_KEYS = ("n", "chunk_id", "section_path", "question", "answer", "score")


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _score_of(item) -> float | None:
    """条目分数;非 dict 或非法 score(非数值/bool/NaN/∞)→ None,整条跳过。"""
    if not isinstance(item, dict):
        return None
    score = item.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        return None
    return float(score)


def _rank_of(item: dict) -> int:
    """排名键 n;缺/非 int 按 0 兜底(cap_evidence 同款约定,稳定排序保原序)。"""
    n = item.get("n")
    return n if isinstance(n, int) else 0


def compute_evidence_confidence(evidence: list[dict]) -> tuple[float, dict]:
    """返回 (confidence, 信号 dict);信号键固定 top1_score/valid_count/margin/top2_score。"""
    scored = []
    for item in evidence:
        score = _score_of(item)
        if score is not None:
            scored.append((_rank_of(item), score))
    if not scored:
        return 0.0, {"top1_score": 0.0, "valid_count": 0, "margin": 0.0, "top2_score": 0.0}
    scored.sort(key=lambda pair: pair[0])
    top1 = scored[0][1]
    top2 = scored[1][1] if len(scored) > 1 else 0.0
    valid_count = sum(1 for _, score in scored if score >= VALID_SCORE_FLOOR)
    margin = _clip01(top1 - top2)
    w_s1, w_valid, w_margin = GATE_WEIGHTS
    confidence = (w_s1 * _clip01(top1)
                  + w_valid * min(valid_count / VALID_COUNT_CAP, 1.0)
                  + w_margin * margin)
    return confidence, {"top1_score": top1, "valid_count": valid_count,
                        "margin": margin, "top2_score": top2}


def snapshot_evidence(items: list[dict], limit: int = 5) -> list[dict] | None:
    """落池召回快照:按 n 升序取前 limit 条(只留六字段);空输入 → None(DB NULL)。"""
    rows = sorted((item for item in items if isinstance(item, dict)), key=_rank_of)
    if not rows:
        return None
    return [{key: row.get(key) for key in _SNAPSHOT_KEYS} for row in rows[:limit]]
