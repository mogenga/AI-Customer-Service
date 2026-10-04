# evals/rag_metrics.py
"""评估指标(ch04):全部纯函数,无 IO。命中判定沿用 ch03 惯例:
chunk 的 category+section_path+questions 拼串包含 signal 即命中。

注:ch03 evals/run_retrieval_eval.py 的拼串字段序是 category+questions+section_path,
本模块按计划取 category+section_path+questions——子串命中语义下字段序不影响结果。
"""

# 与 app/services/chat_service.py 的 _REFUSAL_MARKER 逐字节同源(U+3010…U+3011),
# tests/test_rag_metrics.py 有同源钉子,漂移必红。
_REFUSAL_MARKER = "【无法回答】"


def chunk_blob(row) -> str:
    """知识块拼串:category + section_path(None→空串)+ questions。

    row duck-typed:有 category/section_path/questions 属性即可
    (knowledge_chunks ORM 行与 SimpleNamespace 都能用)。
    """
    return f"{row.category} {row.section_path or ''} {row.questions}"


def first_hit_rank(blobs: list[str], signals: list[str]) -> int:
    """按排名序遍历,首个命中任一 signal(子串)的排名,1-based;全不中 → 0。"""
    for rank, blob in enumerate(blobs, start=1):
        if any(sig in blob for sig in signals):
            return rank
    return 0


def mrr(cases: list[tuple[list[str], list[str]]]) -> float:
    """MRR:cases 每项 (ranked_blobs, signals);单题值 = 1/first_hit_rank(未命中 0),对题均值。

    空 cases → 0.0(防除零)。
    """
    if not cases:
        return 0.0
    total = 0.0
    for blobs, signals in cases:
        rank = first_hit_rank(blobs, signals)
        total += 1.0 / rank if rank else 0.0
    return total / len(cases)


def recall_at_k(ranked_blobs: list[str], signals: list[str], k: int = 5) -> float:
    """Recall@k:top-k 内命中的 signals 数 / signals 总数。

    signal 去重(同一 signal 在多个 blob 命中只计一次,结果不超 1);
    signals 空 → 0.0(不该发生,防御)。
    """
    if not signals:
        return 0.0
    top = ranked_blobs[:k]
    unique = set(signals)
    hit = sum(1 for sig in unique if any(sig in blob for blob in top))
    return min(1.0, hit / len(unique))


def evidence_coverage(ranked_blobs: list[str], signals: list[str], k: int = 10) -> float:
    """证据覆盖度(单题):全部 signals 都在 top-k 内命中 → 1.0,缺一 → 0.0。

    signals 空 → 0.0(无证据要求 ≠ 完美覆盖)。
    """
    if not signals:
        return 0.0
    top = ranked_blobs[:k]
    return float(all(any(sig in blob for blob in top) for sig in set(signals)))


def bucket_mrr(cases: list[tuple[list[str], list[str]]]) -> float:
    """mrr 的桶级别名(语义自明,T16 按 桶×策略 调用)。"""
    return mrr(cases)


def bucket_recall(cases: list[tuple[list[str], list[str]]], k: int = 5) -> float:
    """Recall@k 对题均值包装;空 cases → 0.0。"""
    if not cases:
        return 0.0
    return sum(recall_at_k(blobs, signals, k) for blobs, signals in cases) / len(cases)


def bucket_evidence_coverage(cases: list[tuple[list[str], list[str]]], k: int = 10) -> float:
    """证据覆盖度对题均值:全 signals 进 top-k 的题占比;空 cases → 0.0。"""
    if not cases:
        return 0.0
    return sum(evidence_coverage(blobs, signals, k) for blobs, signals in cases) / len(cases)


def is_refusal(text: str) -> bool:
    """拒答判定:lstrip 后以「【无法回答】」开头(容忍模型前导空格);空串 → False。"""
    return text.lstrip().startswith(_REFUSAL_MARKER)


def answer_coverage(answers: list[str]) -> float:
    """答案覆盖度:非拒答(实质回答)占比;空列表 → 0.0。与 oob_refusal_rate 互补。"""
    if not answers:
        return 0.0
    return sum(1 for a in answers if not is_refusal(a)) / len(answers)


def oob_refusal_rate(answers: list[str]) -> float:
    """库外拒答率:拒答占比;空列表 → 0.0。"""
    if not answers:
        return 0.0
    return sum(1 for a in answers if is_refusal(a)) / len(answers)
