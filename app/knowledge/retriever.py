# app/knowledge/retriever.py
"""检索器(ch04):四策略统一入口,评估与上线管线共用同一实现。

策略:dense / bm25 单路直取;hybrid 两路 RRF;hybrid_rerank 在 hybrid 候选上重排。
异常不吞(embed/rerank/Milvus 失败直接抛,由 ToolRegistry / 评估脚本兜底)。

接口拆两个函数(计划钉死):重排的 documents 必须是证据文本而非 id 串——文本要等工具层/
评估层回查 MySQL 后才有;所以 retrieve 只做检索融合(retrieve_with_rerank 负责候选→重排→
按分降序取 top_k,入参带 texts_by_id)。T9 工具与 T16 评估都调这两个入口。
"""
import logging
from typing import Literal

__all__ = ["Strategy", "interleave_first_last", "retrieve", "retrieve_with_rerank"]

logger = logging.getLogger(__name__)

Strategy = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


def interleave_first_last(k: int) -> list[int]:
    """证据装进 prompt 的顺序:第 1 名开头、第 2 名收尾(lost-in-the-middle 缓解),其余居中。

    k<=0 返回 [](防御:排名序不会为 0,负数更不会;range 空区间自然给出)。
    """
    if k <= 2:
        return list(range(1, k + 1))    # k<=0 时 range 为空,自然返 []
    return [1, *range(3, k + 1), 2]


async def retrieve(*, store, query_text: str, query_vector: list[float],
                   strategy: Strategy, top_k: int,
                   category: str | None = None, candidates: int = 50) -> list[tuple[int, float]]:
    """三路直取分发:返回 [(chunk_id, score)] 排名序(单路为相似度/BM25 分,hybrid 为 RRF 融合分)。

    hybrid_rerank 不是本函数的分支:重排需候选 id → 证据文本(MySQL 回查),入口在
    retrieve_with_rerank;传此策略到这里即 ValueError,防误用被静默降级成 hybrid。
    """
    if strategy == "dense":
        return await store.search_dense_ids(query_vector, top_k, category)
    if strategy == "bm25":
        return await store.search_bm25_ids(query_text, top_k, category)
    if strategy == "hybrid":
        return await store.hybrid_search_ids(query_text, query_vector, top_k, category, candidates)
    if strategy == "hybrid_rerank":
        raise ValueError("hybrid_rerank 须走 retrieve_with_rerank(重排需 texts_by_id 回查证据文本)")
    raise ValueError(f"未知策略: {strategy}")


async def retrieve_with_rerank(*, store, reranker, query_text: str, query_vector: list[float],
                               top_k: int, texts_by_id: dict[int, str],
                               category: str | None = None,
                               candidates: int = 50) -> list[tuple[int, float]]:
    """hybrid_rerank:hybrid 取候选 → 重排(rerank 的 documents 是候选 id 对应的证据文本)
    → 按 relevance_score 降序取 top_k。返回 [(chunk_id, rerank_score)]。

    - 候选数:store 侧 top_k 取 max(candidates, top_k)、candidates 透传(两路各取 candidates
      进 RRF),尽力保证候选不小于 top_k 也不小于声明的候选数
      (store 侧融合池上限 2×candidates,极端 top_k 超限时按实际上限降级,见 milvus_store)。
    - 降序语义(实现拍板):T4 的 rerank 按上游排名序透传、不本地重排——语义上是降序但无排序
      契约,防御起见按 score 降序自排一次再截 top_k(稳定排序,同分保上游相对序)。
    - texts_by_id 缺行(回查漏块)时该候选跳过重排(并 warn 一次)——Milvus 命中但 MySQL 缺行
      是已知的双写极端形态,重排少一条好过整问失败;候选全缺行 / rerank 返回空(合法无匹配)→ []。
    """
    cand = await store.hybrid_search_ids(query_text, query_vector,
                                         max(candidates, top_k), category, candidates)
    if not cand:
        return []
    docs: list[str] = []
    ids_kept: list[int] = []
    for cid, _score in cand:
        text = texts_by_id.get(cid)
        if text is None:
            logger.warning("hybrid_rerank: 候选 chunk_id=%s 在 texts_by_id 缺行,跳过重排", cid)
            continue
        docs.append(text)
        ids_kept.append(cid)
    if not docs:
        return []
    ranked = await reranker.rerank(query_text, docs, top_n=top_k)
    top = sorted(ranked, key=lambda pair: pair[1], reverse=True)[:top_k]
    return [(ids_kept[i], score) for i, score in top]
