# tests/test_retriever.py
"""四策略分发(fake store/reranker 注入,不出网)+ 首尾放置纯函数。

断言咬合点:各策略入参透传形态、hybrid_rerank 的候选→文本→重排→降序链路、
缺行候选跳过(不进 docs 不进结果)、category 四路径全透传、interleave 首尾放置。
"""
import logging

import pytest

from app.knowledge.retriever import (interleave_first_last, rerank_candidates, retrieve,
                                     retrieve_with_rerank)

QUERY = "猫砂盆怎么选"
VECTOR = [0.1, 0.2, 0.3]


class FakeStore:
    """最小 fake:三路检索按预设返回 (id, score)(尊重 top_k 截断,仿真 store);记录每次调用入参。"""

    def __init__(self, dense=None, bm25=None, hybrid=None):
        self.calls = []
        self._dense = dense or []
        self._bm25 = bm25 or []
        self._hybrid = hybrid or []

    async def search_dense_ids(self, vector, top_k, category=None):
        self.calls.append(("dense", {"vector": vector, "top_k": top_k, "category": category}))
        return list(self._dense[:top_k])

    async def search_bm25_ids(self, query_text, top_k, category=None):
        self.calls.append(("bm25", {"query_text": query_text, "top_k": top_k, "category": category}))
        return list(self._bm25[:top_k])

    async def hybrid_search_ids(self, query_text, query_vector, top_k, category=None, candidates=50):
        self.calls.append(("hybrid", {"query_text": query_text, "query_vector": query_vector,
                                      "top_k": top_k, "category": category,
                                      "candidates": candidates}))
        return list(self._hybrid[:top_k])


class FakeReranker:
    """最小 fake:记录 (query, documents, top_n);按脚本返回 [(documents 下标, score)](上游排名序,可不降序)。"""

    def __init__(self, ranked=None):
        self.calls = []
        self._ranked = ranked or []

    async def rerank(self, query, documents, top_n):
        self.calls.append({"query": query, "documents": list(documents), "top_n": top_n})
        return list(self._ranked)


# ── interleave_first_last:首尾放置纯函数 ──

def test_interleave_first_last():
    assert interleave_first_last(1) == [1]
    assert interleave_first_last(2) == [1, 2]
    assert interleave_first_last(5) == [1, 3, 4, 5, 2]     # 第 1 名开头、第 2 名收尾


def test_interleave_first_last_defensive_and_spot_check():
    """k<=0 返回 [](防御:排名序不会为 0/负);k=10 抽查首尾且为 1..k 的置换。"""
    assert interleave_first_last(0) == []
    assert interleave_first_last(-3) == []
    out = interleave_first_last(10)
    assert out == [1, 3, 4, 5, 6, 7, 8, 9, 10, 2]
    assert out[0] == 1 and out[-1] == 2           # 首 = 第 1 名,尾 = 第 2 名
    assert sorted(out) == list(range(1, 11))      # 是 1..k 的置换,不重不漏


# ── retrieve:三路直取分发 ──

async def test_dense_uses_dense_ids_only():
    store = FakeStore(dense=[(7, 0.92), (3, 0.51)])
    reranker = FakeReranker()
    out = await retrieve(store=store, query_text=QUERY, query_vector=VECTOR,
                         strategy="dense", top_k=2, category="商品FAQ")
    assert out == [(7, 0.92), (3, 0.51)]
    assert store.calls == [("dense", {"vector": VECTOR, "top_k": 2, "category": "商品FAQ"})]
    assert reranker.calls == []                   # 单路直取,不碰 reranker


async def test_bm25_passes_raw_text():
    """BM25 路喂原始查询文本(服务端 BM25 Function 现场编码,T5 止损点形态)。"""
    store = FakeStore(bm25=[(1, 2.36)])
    out = await retrieve(store=store, query_text=QUERY, query_vector=VECTOR,
                         strategy="bm25", top_k=3)
    assert out == [(1, 2.36)]
    assert store.calls == [("bm25", {"query_text": QUERY, "top_k": 3, "category": None})]


async def test_hybrid_no_rerank_call():
    store = FakeStore(hybrid=[(4, 0.0328), (1, 0.0161)])
    reranker = FakeReranker()
    out = await retrieve(store=store, query_text=QUERY, query_vector=VECTOR,
                         strategy="hybrid", top_k=2, category="售后", candidates=50)
    assert out == [(4, 0.0328), (1, 0.0161)]
    assert store.calls == [("hybrid", {"query_text": QUERY, "query_vector": VECTOR,
                                       "top_k": 2, "category": "售后", "candidates": 50})]
    assert reranker.calls == []                   # hybrid 只融合,不重排


async def test_retrieve_rejects_hybrid_rerank_and_unknown():
    """hybrid_rerank 须走 retrieve_with_rerank:传到 retrieve 即 ValueError(防静默降级成 hybrid);
    未知策略同样炸,且拒绝发生在任何检索之前。"""
    store = FakeStore(hybrid=[(1, 0.1)])
    with pytest.raises(ValueError, match="retrieve_with_rerank"):
        await retrieve(store=store, query_text=QUERY, query_vector=VECTOR,
                       strategy="hybrid_rerank", top_k=2)
    assert store.calls == []
    with pytest.raises(ValueError, match="未知策略"):
        await retrieve(store=store, query_text=QUERY, query_vector=VECTOR,
                       strategy="sparse", top_k=2)
    assert store.calls == []


# ── category 透传:四路径 ──

async def test_category_filter_passed_through_all_strategies():
    """category 在 dense/bm25/hybrid/带 rerank 四路径全透传;None 也不被吞成默认过滤。"""
    for strategy in ("dense", "bm25", "hybrid"):
        store = FakeStore(dense=[(1, 0.9)], bm25=[(1, 2.0)], hybrid=[(1, 0.5)])
        await retrieve(store=store, query_text=QUERY, query_vector=VECTOR,
                       strategy=strategy, top_k=1, category="商品FAQ")
        assert store.calls[0][1]["category"] == "商品FAQ", strategy

    store = FakeStore(hybrid=[(1, 0.5)])
    await retrieve_with_rerank(store=store, reranker=FakeReranker(ranked=[(0, 0.8)]),
                               query_text=QUERY, query_vector=VECTOR, top_k=1,
                               texts_by_id={1: "t1"}, category="退货政策")
    assert store.calls[0][1]["category"] == "退货政策"

    store = FakeStore(hybrid=[(1, 0.5)])
    await retrieve_with_rerank(store=store, reranker=FakeReranker(ranked=[(0, 0.8)]),
                               query_text=QUERY, query_vector=VECTOR, top_k=1,
                               texts_by_id={1: "t1"})
    assert store.calls[0][1]["category"] is None


# ── retrieve_with_rerank:候选 → 文本 → 重排 → 降序 ──

async def test_hybrid_rerank_candidates_then_topn():
    """hybrid 取 hybrid_candidates 候选 → rerank top_n=top_k → 按分数降序;reranker 收到的是 id 对应的文本。"""
    texts = {11: "文本11", 12: "文本12", 13: "文本13", 14: "文本14", 15: "文本15"}
    store = FakeStore(hybrid=[(11, 0.05), (12, 0.04), (13, 0.03), (14, 0.02), (15, 0.01)])
    # 上游排名序(不降序):下标 2 最高、0 最低
    reranker = FakeReranker(ranked=[(0, 0.1), (2, 0.9), (1, 0.5)])
    out = await retrieve_with_rerank(store=store, reranker=reranker, query_text=QUERY,
                                     query_vector=VECTOR, top_k=2, texts_by_id=texts,
                                     candidates=3)
    # store 侧:融合上限 = max(candidates, top_k)=3,两路各取 candidates=3
    assert store.calls == [("hybrid", {"query_text": QUERY, "query_vector": VECTOR,
                                       "top_k": 3, "category": None, "candidates": 3})]
    # reranker 收到候选 id 对应的证据文本,顺序 = 候选序(fake store 尊重 top_k 只回前 3 个候选)
    assert reranker.calls == [{"query": QUERY, "documents": ["文本11", "文本12", "文本13"],
                               "top_n": 2}]
    # 按分降序取 top_k:0.9(→id 13)在前,0.5(→id 12)在后,0.1(→id 11)被挤出
    assert out == [(13, 0.9), (12, 0.5)]


async def test_hybrid_rerank_store_limit_is_max_candidates_topk():
    """store 侧融合上限 = max(candidates, top_k):top_k 小于候选数取 candidates,反之取 top_k。"""
    store = FakeStore(hybrid=[(1, 0.1)])
    await retrieve_with_rerank(store=store, reranker=FakeReranker(ranked=[(0, 0.9)]),
                               query_text=QUERY, query_vector=VECTOR, top_k=2,
                               texts_by_id={1: "t"}, candidates=50)
    assert store.calls[0][1]["top_k"] == 50        # top_k(2) < candidates(50) → 50

    store = FakeStore(hybrid=[(1, 0.1)])
    await retrieve_with_rerank(store=store, reranker=FakeReranker(ranked=[(0, 0.9)]),
                               query_text=QUERY, query_vector=VECTOR, top_k=60,
                               texts_by_id={1: "t"}, candidates=50)
    assert store.calls[0][1]["top_k"] == 60        # top_k > candidates → top_k,候选仍够排


async def test_hybrid_rerank_orders_by_score_desc():
    """降序语义(实现拍板):T4 rerank 按上游排名序透传、不保证降序,此处按分自排一次;同分保上游序。"""
    texts = {5: "t5", 6: "t6", 7: "t7", 8: "t8"}
    store = FakeStore(hybrid=[(5, 0.4), (6, 0.3), (7, 0.2), (8, 0.1)])
    reranker = FakeReranker(ranked=[(3, 0.1), (0, 0.4), (2, 0.9), (1, 0.4)])   # 乱序 + 同分
    out = await retrieve_with_rerank(store=store, reranker=reranker, query_text=QUERY,
                                     query_vector=VECTOR, top_k=3, texts_by_id=texts,
                                     candidates=4)
    assert out == [(7, 0.9), (5, 0.4), (6, 0.4)]   # 降序;同分 0.4 保上游相对序(稳定排序),0.1 挤出


async def test_hybrid_rerank_skips_missing_text_rows(caplog):
    """texts_by_id 缺行(回查漏块)的候选跳过:不进 docs 不进结果,warn 一次;其余照常重排。"""
    texts = {11: "文本11", 13: "文本13"}            # 12 缺行
    store = FakeStore(hybrid=[(11, 0.5), (12, 0.4), (13, 0.3)])
    reranker = FakeReranker(ranked=[(1, 0.8), (0, 0.6)])
    with caplog.at_level(logging.WARNING, logger="app.knowledge.retriever"):
        out = await retrieve_with_rerank(store=store, reranker=reranker, query_text=QUERY,
                                         query_vector=VECTOR, top_k=2, texts_by_id=texts,
                                         candidates=3)
    assert reranker.calls[0]["documents"] == ["文本11", "文本13"]   # 12 不进 reranker
    assert out == [(13, 0.8), (11, 0.6)]                            # 12 也不会凭空出现在结果
    warns = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 1 and "12" in warns[0].getMessage()        # 缺行 warn 一次,消息带 chunk_id


async def test_hybrid_rerank_all_missing_returns_empty_without_rerank(caplog):
    """候选全缺行 → 返回 [] 且不外呼重排;每条缺行各 warn 一次。"""
    store = FakeStore(hybrid=[(11, 0.5), (12, 0.4)])
    reranker = FakeReranker()
    with caplog.at_level(logging.WARNING, logger="app.knowledge.retriever"):
        out = await retrieve_with_rerank(store=store, reranker=reranker, query_text=QUERY,
                                         query_vector=VECTOR, top_k=2, texts_by_id={},
                                         candidates=2)
    assert out == []
    assert reranker.calls == []
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 2


async def test_hybrid_rerank_empty_candidates_returns_empty():
    """hybrid 零候选(集合空/过滤全挡)→ 返回 [] 且不外呼重排;取候选仍按 max(candidates, top_k)。"""
    store = FakeStore(hybrid=[])
    reranker = FakeReranker()
    out = await retrieve_with_rerank(store=store, reranker=reranker, query_text=QUERY,
                                     query_vector=VECTOR, top_k=2, texts_by_id={1: "t"})
    assert out == []
    assert store.calls[0][1]["top_k"] == 50
    assert reranker.calls == []


async def test_hybrid_rerank_empty_ranked_returns_empty():
    """rerank 返回空(top_n 内无匹配,T4 合法形态)→ 返回 [];top_n 仍按 top_k 传。"""
    store = FakeStore(hybrid=[(11, 0.5)])
    reranker = FakeReranker(ranked=[])
    out = await retrieve_with_rerank(store=store, reranker=reranker, query_text=QUERY,
                                     query_vector=VECTOR, top_k=2, texts_by_id={11: "t"})
    assert out == []
    assert reranker.calls[0]["top_n"] == 2


# ── rerank_candidates:多查询独立重排 → chunk_id 去重取最高分 → 降序截 top_k ──

class QueryStore:
    """多查询 fake:按 query_text 回候选(尊重 top_k 截断);记录每次调用入参。"""

    def __init__(self, by_query=None):
        self.calls = []
        self._by_query = by_query or {}

    async def hybrid_search_ids(self, query_text, query_vector, top_k, category=None, candidates=50):
        self.calls.append({"query_text": query_text, "query_vector": list(query_vector),
                           "top_k": top_k, "category": category, "candidates": candidates})
        return list(self._by_query.get(query_text, [])[:top_k])


class QueryReranker:
    """多查询 fake:按 query 返回 [(documents 下标, score)](上游排名序,可不降序)。"""

    def __init__(self, by_query=None):
        self.calls = []
        self._by_query = by_query or {}

    async def rerank(self, query, documents, top_n):
        self.calls.append({"query": query, "documents": list(documents), "top_n": top_n})
        return list(self._by_query.get(query, []))


async def test_rerank_candidates_single_query_equals_retrieve_with_rerank():
    """单查询路径逐字等价:store/reranker 入参和返回结果与 retrieve_with_rerank 完全一致。"""
    texts = {11: "文本11", 12: "文本12", 13: "文本13"}
    hybrid = [(11, 0.05), (12, 0.04), (13, 0.03)]
    script = [(0, 0.1), (2, 0.9), (1, 0.5)]
    store_a, reranker_a = FakeStore(hybrid=list(hybrid)), FakeReranker(ranked=list(script))
    expected = await retrieve_with_rerank(store=store_a, reranker=reranker_a, query_text=QUERY,
                                          query_vector=VECTOR, top_k=2, texts_by_id=texts,
                                          candidates=3)
    store_b, reranker_b = FakeStore(hybrid=list(hybrid)), FakeReranker(ranked=list(script))
    got = await rerank_candidates(store=store_b, reranker=reranker_b,
                                  ranked_queries=[QUERY], query_vectors=[VECTOR],
                                  top_k=2, texts_by_id=texts, candidates=3)
    assert got == expected == [(13, 0.9), (12, 0.5)]
    assert store_b.calls == store_a.calls
    assert reranker_b.calls == reranker_a.calls


async def test_rerank_candidates_empty_queries_returns_empty_without_calls():
    """空查询列表 → [];不外呼 store/reranker(调用方空输入守卫的最后一道)。"""
    store, reranker = FakeStore(hybrid=[(1, 0.1)]), FakeReranker(ranked=[(0, 0.9)])
    out = await rerank_candidates(store=store, reranker=reranker, ranked_queries=[],
                                  query_vectors=[], top_k=2, texts_by_id={1: "t"})
    assert out == []
    assert store.calls == [] and reranker.calls == []


async def test_rerank_candidates_multi_query_dedupes_by_max_score():
    """两查询各自 hybrid+rerank;同一 chunk 命中两次取最高分(不是先到先得),降序截 top_k。

    q1: 11=0.6, 12=0.2;q2: 12=0.7, 13=0.4 → 合并 12 取 0.7 → 12, 11, 13。
    """
    texts = {11: "T11", 12: "T12", 13: "T13"}
    store = QueryStore({"查一": [(11, 0.05), (12, 0.04)],
                        "查二": [(12, 0.03), (13, 0.02)]})
    reranker = QueryReranker({"查一": [(0, 0.6), (1, 0.2)],
                              "查二": [(0, 0.7), (1, 0.4)]})
    out = await rerank_candidates(store=store, reranker=reranker,
                                  ranked_queries=["查一", "查二"],
                                  query_vectors=[[0.1], [0.2]], top_k=3, texts_by_id=texts,
                                  candidates=3)
    assert out == [(12, 0.7), (11, 0.6), (13, 0.4)]   # 12 出现一次且取 q2 的 0.7

    # 每查询独立 hybrid(同 max(candidates, top_k)/candidates 语义)与独立 rerank(top_n=top_k)
    assert [c["query_text"] for c in store.calls] == ["查一", "查二"]
    assert [c["query_vector"] for c in store.calls] == [[0.1], [0.2]]
    assert all(c["top_k"] == 3 and c["candidates"] == 3 for c in store.calls)
    assert reranker.calls == [
        {"query": "查一", "documents": ["T11", "T12"], "top_n": 3},
        {"query": "查二", "documents": ["T12", "T13"], "top_n": 3},
    ]


async def test_rerank_candidates_dedupe_then_truncate_top_k():
    """先按 chunk_id 去重再截 top_k:重复命中不占名额(未去重时 top_k=2 会挤掉真第 2 名)。"""
    texts = {1: "T1", 2: "T2", 3: "T3"}
    store = QueryStore({"a": [(1, 0.1), (2, 0.1)], "b": [(1, 0.1), (3, 0.1)]})
    reranker = QueryReranker({"a": [(0, 0.9), (1, 0.5)], "b": [(0, 0.8), (1, 0.4)]})
    out = await rerank_candidates(store=store, reranker=reranker, ranked_queries=["a", "b"],
                                  query_vectors=[[0.1], [0.2]], top_k=2, texts_by_id=texts,
                                  candidates=2)
    assert out == [(1, 0.9), (2, 0.5)]   # 1 去重后仍是第 1;2(0.5)压过 3(0.4),top_k=2 生效


async def test_rerank_candidates_skips_missing_texts_and_warns(caplog):
    """缺行候选按查询各自跳过并 warn(不进 docs 不进结果);某查询候选全缺行 → 该查询无贡献。"""
    texts = {11: "T11"}
    store = QueryStore({"a": [(11, 0.5), (12, 0.4)], "b": [(12, 0.4)]})
    reranker = QueryReranker({"a": [(0, 0.8)]})
    with caplog.at_level(logging.WARNING, logger="app.knowledge.retriever"):
        out = await rerank_candidates(store=store, reranker=reranker,
                                      ranked_queries=["a", "b"], query_vectors=[[0.1], [0.2]],
                                      top_k=2, texts_by_id=texts, candidates=2)
    assert out == [(11, 0.8)]
    assert [c["query"] for c in reranker.calls] == ["a"]   # b 全缺行,不外呼重排
    warns = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 2 and all("12" in w.getMessage() for w in warns)
