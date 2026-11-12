# tests/test_tools_after_sales.py
"""after_sales_retrieve 工具单测:多查询合并去重 / n 与 interleave / 检索闸 / 空输入守卫。

fake 全注入不出网(沿用 test_tools_knowledge 风格):
- FakeEmbedder 按文本长度给向量,记录每次 embed 调用(逐条 embed_query 的观测点)
- QueryStore 按 query_text 预置 hybrid 候选,记录每次调用入参
- QueryReranker 按 query_text 返回 [(下标, 分数)](上游排名序)
- FakeSink 记录落池调用
- FakeRepo 记录 get_by_ids 入参(候选并集回查的观测点)
"""
import json
import logging
from dataclasses import dataclass, field

import pytest

import app.tools.after_sales as after_sales_mod
from app.core.config import Settings
from app.tools.after_sales import make_after_sales_retrieve

# 文案与 app.tools.knowledge 同源(逐字钉死)
HINT_MISS = "未检索到相关知识,请告知用户暂无法回答该问题,不要编造"
HINT_GATE = "检索证据不足,请告知用户暂无法回答"
HINT_DRIFT = "知识库索引异常,请告知用户暂时无法回答并建议稍后重试或转人工,不要编造"


def _stub_settings(**over):
    kwargs = {"_env_file": None, "llm_base_url": "https://x", "llm_api_key": "k", "llm_model": "m",
              "embed_api_key": "sk-test", "embed_dim": 8, "faq_top_k": 3,
              "rerank_refusal_threshold": 0.5, "hybrid_candidates": 5}
    kwargs.update(over)
    return Settings(**kwargs)


class FakeEmbedder:
    """按文本长度给向量(不同查询向量可区分);记录每次 aembed_documents 的入参。"""

    def __init__(self):
        self.texts = []

    async def aembed_documents(self, texts):
        self.texts.append(list(texts))
        return [[float(len(t))] * 8 for t in texts]


class QueryStore:
    """按 query_text 返回预置 hybrid 候选(尊重 top_k 截断);记录每次调用入参。"""

    def __init__(self, by_query=None):
        self.calls = []
        self._by_query = dict(by_query or {})

    async def hybrid_search_ids(self, query_text, query_vector, top_k, category=None, candidates=50):
        self.calls.append({"query_text": query_text, "query_vector": list(query_vector),
                           "top_k": top_k, "category": category, "candidates": candidates})
        return list(self._by_query.get(query_text, [])[:top_k])


class QueryReranker:
    """按 query 返回预置 [(documents 下标, score)];记录每次调用。"""

    def __init__(self, by_query=None):
        self.calls = []
        self._by_query = dict(by_query or {})

    async def rerank(self, query, documents, top_n):
        self.calls.append({"query": query, "documents": list(documents), "top_n": top_n})
        return list(self._by_query.get(query, []))


class FakeSink:
    """make_low_conf_sink 产物同签名(*, original_question=None, retrieved_chunks=None);只记录。"""

    def __init__(self):
        self.calls = []

    async def __call__(self, raw_question, source, reason, conversation_id=None,
                       *, original_question=None, retrieved_chunks=None):
        self.calls.append({"raw_question": raw_question, "source": source,
                           "reason": reason, "conversation_id": conversation_id,
                           "original_question": original_question,
                           "retrieved_chunks": retrieved_chunks})


class FakeSessionFactory:
    def __call__(self):
        return self          # 工具体走 `async with session_factory() as ...`

    async def __aenter__(self):
        return object()

    async def __aexit__(self, *exc):
        return False


class FakeRepoRow:
    def __init__(self, id, question, answer, category, section_path=None):
        self.id, self.questions, self.answer, self.category = id, question, answer, category
        self.section_path = section_path


@dataclass
class RepoCapture:
    rows_by_id: dict
    calls: list = field(default_factory=list)


def _patch_repo(monkeypatch, rows_by_id) -> RepoCapture:
    capture = RepoCapture(rows_by_id=rows_by_id)

    class FakeRepo:
        def __init__(self, session):
            pass

        async def get_by_ids(self, ids):
            capture.calls.append(list(ids))
            return [rows_by_id[i] for i in ids if i in rows_by_id]   # 按给定序,缺行滤掉

    monkeypatch.setattr(after_sales_mod, "KnowledgeChunkRepo", FakeRepo)
    return capture


@dataclass
class FakeStack:
    settings: Settings = field(default_factory=_stub_settings)
    embedder: FakeEmbedder = field(default_factory=FakeEmbedder)
    store: QueryStore = field(default_factory=QueryStore)
    reranker: QueryReranker = field(default_factory=QueryReranker)
    sink: FakeSink = field(default_factory=FakeSink)

    def tool(self, conversation_id="c-1", user_message=None, sink=...):
        return make_after_sales_retrieve(
            FakeSessionFactory(), self.settings,
            embedder=self.embedder, store=self.store, reranker=self.reranker,
            low_conf_sink=self.sink if sink is ... else sink,
            conversation_id=conversation_id, user_message=user_message)


@pytest.fixture
def fake_stack():
    return FakeStack()


ROWS = {
    11: FakeRepoRow(11, "问题A", "答案A", "售后政策", "退货政策/条件"),
    12: FakeRepoRow(12, "问题B", "答案B", "售后政策", "退货政策/运费"),
    13: FakeRepoRow(13, "问题C", "答案C", "售后政策", "退货政策/例外"),
}


async def test_multi_query_dedupes_max_score_and_interleaves(fake_stack, monkeypatch):
    """两查询各自 hybrid+rerank;同一 chunk 命中取最高分,合并后 n=1..k 连续,
    数组按 interleave_first_last 首尾放置;命中不带 hint、不落池。"""
    capture = _patch_repo(monkeypatch, ROWS)
    fake_stack.store = QueryStore({
        "退货条件": [(11, 0.05), (12, 0.04)],
        "运费承担方": [(12, 0.03), (13, 0.02)],
    })
    fake_stack.reranker = QueryReranker({
        "退货条件": [(0, 0.6), (1, 0.2)],     # 11=0.6, 12=0.2
        "运费承担方": [(0, 0.7), (1, 0.4)],   # 12=0.7(取高分), 13=0.4
    })
    out = json.loads(await fake_stack.tool().ainvoke({"queries": ["退货条件", "运费承担方"]}))

    assert set(out) == {"results"}                       # 命中不带 hint
    items = out["results"]
    # 合并降序:12(0.7) > 11(0.6) > 13(0.4);interleave_first_last(3) = [1,3,2]
    assert [i["n"] for i in items] == [1, 3, 2]
    assert [i["chunk_id"] for i in items] == [12, 13, 11]
    assert [i["score"] for i in items] == [0.7, 0.4, 0.6]
    assert set(items[0]) == {"n", "chunk_id", "section_path",
                             "question", "answer", "category", "score"}
    assert items[0]["section_path"] == "退货政策/运费"
    assert items[1]["question"] == "问题C" and items[1]["category"] == "售后政策"
    assert fake_stack.sink.calls == []                   # 正常命中不落池

    # 逐条 embed_query(每次只编一条),向量随查询不同
    assert fake_stack.embedder.texts == [["退货条件"], ["运费承担方"]]
    # 每查询两次同参 hybrid(先并集回查候选路,再 rerank_candidates 内部路)
    assert len(fake_stack.store.calls) == 4
    calls = fake_stack.store.calls
    assert [c["query_text"] for c in calls] == [
        "退货条件", "运费承担方", "退货条件", "运费承担方"]
    assert calls[0] == calls[2] and calls[1] == calls[3]
    assert calls[0]["query_vector"] == [4.0] * 8
    assert calls[1]["query_vector"] == [5.0] * 8
    assert all(c["top_k"] == 5 and c["category"] is None and c["candidates"] == 5
               for c in calls)
    # 候选并集按首次出现序回查一次;rerank 收到的是 id 对应的证据文本
    assert capture.calls == [[11, 12, 13]]
    assert fake_stack.reranker.calls == [
        {"query": "退货条件", "documents": ["售后政策\n问题A\n答案A", "售后政策\n问题B\n答案B"],
         "top_n": 3},
        {"query": "运费承担方", "documents": ["售后政策\n问题B\n答案B", "售后政策\n问题C\n答案C"],
         "top_n": 3},
    ]


async def test_dedupe_before_top_k_truncate(fake_stack, monkeypatch):
    """先去重再截 top_k:重复命中不占名额(未去重时 top_k=2 会挤掉真正的第 2 名)。"""
    _patch_repo(monkeypatch, ROWS)
    fake_stack.settings = _stub_settings(faq_top_k=2)
    fake_stack.store = QueryStore({"查一": [(11, 0.1), (12, 0.1)], "查二": [(11, 0.1), (13, 0.1)]})
    fake_stack.reranker = QueryReranker({"查一": [(0, 0.9), (1, 0.5)],
                                         "查二": [(0, 0.8), (1, 0.4)]})
    out = json.loads(await fake_stack.tool().ainvoke({"queries": ["查一", "查二"]}))
    assert [i["chunk_id"] for i in out["results"]] == [11, 12]   # 13(0.4)被 top_k 截掉
    assert [i["n"] for i in out["results"]] == [1, 2]            # k=2 时 interleave = [1,2]
    assert [i["score"] for i in out["results"]] == [0.9, 0.5]


async def test_zero_recall_pools_and_returns_gate_hint(fake_stack, monkeypatch):
    """全部查询零候选 → results=[]、gate hint、按「检索零召回」落池;不外呼重排。"""
    _patch_repo(monkeypatch, {})
    fake_stack.store = QueryStore({})                    # 两查询都零候选
    out = json.loads(await fake_stack.tool(user_message="订单 1001 能退吗")
                     .ainvoke({"queries": ["退货条件", "运费承担方"]}))
    assert out == {"results": [], "hint": HINT_GATE}
    (call,) = fake_stack.sink.calls
    assert call == {"raw_question": "退货条件 / 运费承担方",
                    "source": "retrieval_low_conf", "reason": "检索零召回",
                    "conversation_id": "c-1", "original_question": "订单 1001 能退吗",
                    "retrieved_chunks": None}      # 零召回 → NULL,不写 []
    assert fake_stack.reranker.calls == []


async def test_drift_does_not_pool(fake_stack, monkeypatch, caplog):
    """Milvus 有候选但 MySQL 全缺行 = 两库漂移,不是知识缺口:
    drift hint、不落池、不白跑重排,并留 ERROR 日志点名重建。"""
    _patch_repo(monkeypatch, {})
    fake_stack.store = QueryStore({"退货条件": [(11, 0.05)], "运费承担方": [(12, 0.04)]})
    with caplog.at_level(logging.ERROR, logger="app.tools.after_sales"):
        out = json.loads(await fake_stack.tool().ainvoke({"queries": ["退货条件", "运费承担方"]}))
    assert out == {"results": [], "hint": HINT_DRIFT}
    assert fake_stack.sink.calls == []                   # 漂移不落池
    assert fake_stack.reranker.calls == []               # 全缺行,不白跑重排
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert any("索引漂移" in r.getMessage() for r in errors)


async def test_after_sales_gate_pool_includes_snapshot(fake_stack, monkeypatch):
    """低分落池时 sink 收到合并后的召回快照:按排名 n 升序、只留六字段;
    多查询合并去重后的排名序即快照序。"""
    _patch_repo(monkeypatch, ROWS)
    fake_stack.store = QueryStore({"退货条件": [(11, 0.05), (12, 0.04)],
                                   "运费承担方": [(13, 0.03)]})
    fake_stack.reranker = QueryReranker({"退货条件": [(0, 0.3), (1, 0.2)],
                                         "运费承担方": [(0, 0.1)]})
    out = json.loads(await fake_stack.tool().ainvoke({"queries": ["退货条件", "运费承担方"]}))
    assert out == {"results": [], "hint": HINT_GATE}              # top1 0.3 < 0.5 落池
    (call,) = fake_stack.sink.calls
    assert call["retrieved_chunks"] == [
        {"n": 1, "chunk_id": 11, "section_path": "退货政策/条件",
         "question": "问题A", "answer": "答案A", "score": 0.3},
        {"n": 2, "chunk_id": 12, "section_path": "退货政策/运费",
         "question": "问题B", "answer": "答案B", "score": 0.2},
        {"n": 3, "chunk_id": 13, "section_path": "退货政策/例外",
         "question": "问题C", "answer": "答案C", "score": 0.1},
    ]


async def test_low_top1_score_pools_with_gate_hint(fake_stack, monkeypatch):
    """合并后 top1 分数 < 阈值 → results=[]、gate hint、reason 带分数与阈值。"""
    _patch_repo(monkeypatch, ROWS)
    fake_stack.store = QueryStore({"退货条件": [(11, 0.05)]})
    fake_stack.reranker = QueryReranker({"退货条件": [(0, 0.2)]})   # 0.2 < 0.5
    out = json.loads(await fake_stack.tool(user_message="订单 1001 能退吗")
                     .ainvoke({"queries": ["退货条件"]}))
    assert out == {"results": [], "hint": HINT_GATE}
    (call,) = fake_stack.sink.calls
    assert call["source"] == "retrieval_low_conf"
    assert call["reason"] == "重排 top1 分数 0.200 低于阈值 0.5"
    assert call["raw_question"] == "退货条件"
    assert call["original_question"] == "订单 1001 能退吗"


async def test_low_score_without_sink_still_refuses(fake_stack, monkeypatch):
    """low_conf_sink=None(单测形态)→ 闸照常拒答,不因缺 sink 炸。"""
    _patch_repo(monkeypatch, ROWS)
    fake_stack.store = QueryStore({"退货条件": [(11, 0.05)]})
    fake_stack.reranker = QueryReranker({"退货条件": [(0, 0.2)]})
    out = json.loads(await fake_stack.tool(sink=None).ainvoke({"queries": ["退货条件"]}))
    assert out == {"results": [], "hint": HINT_GATE}


@pytest.mark.parametrize("queries", [[], [""], ["   ", "\t"]])
async def test_empty_or_blank_queries_miss_without_calls(fake_stack, monkeypatch, queries):
    """空/纯空白 queries → 未命中 hint;不 embed/不检索/不重排/不落池。"""
    _patch_repo(monkeypatch, ROWS)
    out = json.loads(await fake_stack.tool().ainvoke({"queries": queries}))
    assert out == {"results": [], "hint": HINT_MISS}
    assert fake_stack.embedder.texts == []
    assert fake_stack.store.calls == [] and fake_stack.reranker.calls == []
    assert fake_stack.sink.calls == []


async def test_tool_name(fake_stack):
    assert fake_stack.tool().name == "after_sales_retrieve"
