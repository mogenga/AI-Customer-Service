# app/knowledge/retriever.py
"""检索器(ch04):四策略统一入口,评估与上线管线共用同一实现。

策略:dense / bm25 单路直取;hybrid 两路 RRF;hybrid_rerank 在 hybrid 候选上重排。
异常不吞(embed/rerank/Milvus 失败直接抛,由 ToolRegistry / 评估脚本兜底)。

接口拆两个函数(计划钉死):重排的 documents 必须是证据文本而非 id 串——文本要等工具层/
评估层回查 MySQL 后才有;所以 retrieve 只做检索融合(retrieve_with_rerank 负责候选→重排→
按分降序取 top_k,入参带 texts_by_id)。T9 工具与 T16 评估都调这两个入口。

ch06:多查询检索(ch06 售后扩写)抽出 rerank_candidates——每查询独立 hybrid+rerank,
按 chunk_id 去重取最高分后降序截 top_k;retrieve_with_rerank 退化为它的单查询委托,
行为与 ch04 逐字一致。
"""
import logging
from typing import Literal

__all__ = ["Strategy", "interleave_first_last", "rerank_candidates", "retrieve",
           "retrieve_with_rerank"]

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


async def rerank_candidates(*, store, reranker, ranked_queries: list[str],
                            query_vectors: list[list[float]], top_k: int,
                            texts_by_id: dict[int, str], category: str | None = None,
                            candidates: int = 50) -> list[tuple[int, float]]:
    """多查询 hybrid_rerank:每查询独立 hybrid 取候选 → 独立重排 → 合并。
    返回 [(chunk_id, rerank_score)]:按 chunk_id 去重取最高分,再降序截 top_k。

    - ranked_queries 与 query_vectors 按下标配对(调用方保证等长):按下标取向量,少向量
      在取用处 IndexError(宁可炸得早也不静默丢查询);多余向量忽略。空查询列表 → []。
    - 每查询候选数:store 侧 top_k 取 max(candidates, top_k)、candidates 透传(两路各取
      candidates 进 RRF),尽力保证候选不小于 top_k 也不小于声明的候选数
      (store 侧融合池上限 2×candidates,极端 top_k 超限时按实际上限降级,见 milvus_store)。
    - 降序语义(实现拍板):T4 的 rerank 按上游排名序透传、不本地重排——语义上是降序但无排序
      契约,防御起见按 score 降序自排一次再截 top_k(稳定排序,同分保上游相对序)。
    - texts_by_id 缺行(回查漏块)时该候选跳过重排(并 warn 一次)——Milvus 命中但 MySQL 缺行
      是已知的双写极端形态,重排少一条好过整问失败;候选全缺行 / rerank 返回空(合法无匹配)
      → 该查询无贡献,其余查询照常合并。
    - 去重在截 top_k 之前:重复命中不占名额;同分保先出现的(先查询/先上游排名)。
    """
    best: dict[int, float] = {}
    for i, query_text in enumerate(ranked_queries):
        query_vector = query_vectors[i]   # 等长契约:少向量在此 IndexError,不静默丢查询
        cand = await store.hybrid_search_ids(query_text, query_vector,
                                             max(candidates, top_k), category, candidates)
        if not cand:
            continue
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
            continue
        ranked = await reranker.rerank(query_text, docs, top_n=top_k)
        for doc_index, score in ranked:
            cid = ids_kept[doc_index]
            if cid not in best or score > best[cid]:   # 去重取最高分(同分保先到)
                best[cid] = score
    return sorted(best.items(), key=lambda pair: pair[1], reverse=True)[:top_k]


async def retrieve_with_rerank(*, store, reranker, query_text: str, query_vector: list[float],
                               top_k: int, texts_by_id: dict[int, str],
                               category: str | None = None,
                               candidates: int = 50) -> list[tuple[int, float]]:
    """单查询 hybrid_rerank(ch04 入口,行为保持不变):委托 rerank_candidates 单查询路径。

    参数语义、缺行跳过 warn、降序截断全部见 rerank_candidates;本函数只是历史调用面的
    适配层(query_faq / 评估脚本仍按单 query_text+query_vector 调用)。
    """
    return await rerank_candidates(
        store=store, reranker=reranker, ranked_queries=[query_text],
        query_vectors=[query_vector], top_k=top_k, texts_by_id=texts_by_id,
        category=category, candidates=candidates)
