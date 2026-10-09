# evals/rag_metrics.py
"""评估指标(纯函数,无 IO;对齐参考实现 ch04 eval 的口径)。

- 命中判定:只看 chunk 的 section_path 是否含 expect_section 别名(不掺 questions 文本,
  避免问法字符串假命中——这是与旧 signals 口径的关键修正)。
- Recall@k:按「证据组」计——一题要几组证据,前 k 条里有几组(凑齐一组算一组,部分分)。
- MRR:每组证据各自名次的倒数取平均,漏掉的组记 0(跨文档题两块证据都找齐才得满分;
  不用「最后一块到位」的名次,那样两证据题上限只有 0.5,和单证据题放同一张图会被误读)。
- 证据覆盖度:标准要点(去空白)是否作为子串出现在 Top-K 证据文本(question:answer)里,
  连续比例;要点为空的题返回 None(不参平均)。
- is_refusal:答案是否带线上同款拒答标记(lstrip 容忍前导空白;字节与线上自评闸同源
  钉死——ch05 起标记唯一出处是 app.graph.nodes.agent._REFUSAL_MARKER,旧 chat_service 已删)。
"""
from app.graph.nodes.agent import _REFUSAL_MARKER

__all__ = [
    "norm", "hit_rank", "groups_of", "ranks_per_group", "recall_at", "rr",
    "coverage_mech", "is_refusal", "mean",
]


def norm(s: str) -> str:
    """去所有空白(兼容「每 2 周」↔「每2周」)。要点与证据文本比对前统一走这里。"""
    return "".join((s or "").split())


def hit_rank(hits: list[dict], aliases: list[str]) -> int:
    """这一组证据里任意别名命中的最靠前名次(1-based);一条都没召回返回 0。"""
    for i, h in enumerate(hits):
        sp = h.get("section_path", "") or ""
        if any(w in sp for w in aliases):
            return i + 1
    return 0


def groups_of(sample: dict) -> list[list[str]]:
    """统一成「必须都命中」的组列表:跨文档题写在 expect_sections_all(组内是别名、
    任一命中即可);单证据题就是一个组。"""
    groups = sample.get("expect_sections_all")
    if groups:
        return [g if isinstance(g, list) else [g] for g in groups]
    return [sample["expect_section"]]


def ranks_per_group(hits: list[dict], sample: dict) -> list[int]:
    return [hit_rank(hits, g) for g in groups_of(sample)]


def recall_at(ranks: list[int], k: int) -> float:
    """Recall@k:这题需要的几块证据,有几成在前 k 条里。单证据题就是 0/1;
    跨文档题按组给部分分,凑齐才是 1.00。"""
    return mean([1.0 if 0 < r <= k else 0.0 for r in ranks])


def rr(ranks: list[int]) -> float:
    """MRR:每块证据各自名次倒数取平均,漏的记 0。"""
    return mean([(1.0 / r if r else 0.0) for r in ranks])


def coverage_mech(points: list[str], hits: list[dict]) -> float | None:
    """机械证据覆盖度:要点(去空白)是否作为子串出现在召回证据里;无要点返回 None。"""
    if not points:
        return None
    ev = norm("\n".join(f"{h.get('question', '')}:{h.get('answer', '')}" for h in hits))
    return sum(1 for p in points if norm(p) in ev) / len(points)


def is_refusal(text: str) -> bool:
    """线上同款拒答标记检测(lstrip 容忍前导空白;空串 False)。"""
    return text.lstrip().startswith(_REFUSAL_MARKER)


def mean(xs: list) -> float:
    """对可用样本取均值:None(未评上)先剔除;一个都没有返回 0.0(调用方自行区分)。"""
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else 0.0
