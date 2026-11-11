# tests/test_tools_knowledge.py
"""query_faq v2 单测:引用出参契约 / 检索闸(低分/零召回)落池 / 同义词只进检索侧文本。

fake 五件套全注入不出网(plain class,沿用 ch03 fake embedder/store 风格):
- FakeEmbedder 定长向量,记录 texts(dense 路只吃 normalized 的观测点)
- FakeStore 预置 hybrid 候选,记录每次调用入参(BM25 文本/category 的观测点)
- FakeReranker 按脚本返回 [(下标, 分数)](test_retriever 同形态,上游排名序)
- FakeRewriter ainvoke 返回 content=固定 JSON 的 AIMessage(走真 rewrite_query 解析,
  免真外呼改写模型;ch03 回查 monkeypatch 手法沿用)
- FakeSink 记录落池调用
"""
import asyncio
import json
import logging
import time
from dataclasses import dataclass, field

import pytest
from langchain_core.messages import AIMessage

import app.tools.knowledge as knowledge_mod
from app.core.config import Settings
from app.tools.knowledge import make_query_faq

# 文案在测试里逐字钉死(防「一般规则」回潮,文案改动必须自觉过测试)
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
    """定长向量;记录收到的 texts——dense 路只见 normalized 的观测点。"""

    def __init__(self):
        self.texts = []

    async def aembed_documents(self, texts):
        self.texts.append(list(texts))
        return [[0.5] * 8 for _ in texts]


class FakeStore:
    """hybrid 单路按预设返回 (id, score)(尊重 top_k 截断);记录每次调用入参。"""

    def __init__(self, hybrid=None):
        self.calls = []
        self._hybrid = hybrid or []

    async def hybrid_search_ids(self, query_text, query_vector, top_k, category=None, candidates=50):
        self.calls.append({"query_text": query_text, "query_vector": list(query_vector),
                           "top_k": top_k, "category": category, "candidates": candidates})
        return list(self._hybrid[:top_k])


class FakeReranker:
    """记录 (query, documents, top_n);按脚本返回 [(documents 下标, score)](上游排名序,可不降序)。"""

    def __init__(self, ranked=None):
        self.calls = []
        self._ranked = ranked or []

    async def rerank(self, query, documents, top_n):
        self.calls.append({"query": query, "documents": list(documents), "top_n": top_n})
        return list(self._ranked)


class FakeRewriter:
    """改写 LLM 的 fake:ainvoke 返回 content=固定 JSON 的 AIMessage,走真 rewrite_query 解析。"""

    def __init__(self, normalized="标准问法", synonyms=None):
        self.normalized = normalized
        self.synonyms = list(synonyms or [])
        self.seen = []

    async def ainvoke(self, messages):
        self.seen.append(list(messages))
        return AIMessage(content=json.dumps(
            {"normalized": self.normalized, "synonyms": self.synonyms}, ensure_ascii=False))


class SlowRewriter:
    """改写 LLM 挂住的 fake:睡 1s 再返回正常 JSON——工具必须靠改写超时降级回原话继续检索。"""

    def __init__(self, normalized="标准问法", synonyms=None):
        self.normalized = normalized
        self.synonyms = list(synonyms or [])

    async def ainvoke(self, messages):
        await asyncio.sleep(1)
        return AIMessage(content=json.dumps(
            {"normalized": self.normalized, "synonyms": self.synonyms}, ensure_ascii=False))


class FakeSink:
    """make_low_conf_sink 产物同签名 (raw_question, source, reason, conversation_id,
    *, original_question=None, retrieved_chunks=None);只记录。"""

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
        return self          # 工具体走 `async with session_factory() as ...`,工厂必须可调用

    async def __aenter__(self):
        return object()      # session 占位:Repo 已被 monkeypatch,不真正用

    async def __aexit__(self, *exc):
        return False


class FakeRepoRow:
    def __init__(self, id, question, answer, category, section_path=None):
        self.id, self.questions, self.answer, self.category = id, question, answer, category
        self.section_path = section_path


def _patch_repo(monkeypatch, rows_by_id):
    class FakeRepo:
        def __init__(self, session):
            pass

        async def get_by_ids(self, ids):
            return [rows_by_id[i] for i in ids if i in rows_by_id]   # 按 given 序,缺行滤掉

    monkeypatch.setattr(knowledge_mod, "KnowledgeChunkRepo", FakeRepo)


@dataclass
class FakeStack:
    """五件套 fake + 小阈值 settings(0.5,闸易触发);tool() 组装被测工具。"""

    settings: Settings = field(default_factory=_stub_settings)
    embedder: FakeEmbedder = field(default_factory=FakeEmbedder)
    store: FakeStore = field(default_factory=FakeStore)
    reranker: FakeReranker = field(default_factory=FakeReranker)
    rewriter: FakeRewriter = field(default_factory=FakeRewriter)
    sink: FakeSink = field(default_factory=FakeSink)

    def tool(self, conversation_id="c-1", user_message=None):
        return make_query_faq(FakeSessionFactory(), self.settings,
                              embedder=self.embedder, store=self.store,
                              reranker=self.reranker, rewriter=self.rewriter,
                              low_conf_sink=self.sink, conversation_id=conversation_id,
                              user_message=user_message)


@pytest.fixture
def fake_stack():
    return FakeStack()


async def test_v2_contract_fields_and_n_ordering(fake_stack, monkeypatch):
    """出参 items 含 n(1..k 重排序号)/chunk_id/section_path/question/answer/category/score;
    数组顺序 = 首尾放置序(interleave_first_last),n 随条目走;命中不带 hint、不落池。"""
    rows = {
        11: FakeRepoRow(11, "问题A", "答案A", "商品FAQ > 退换货", "退货政策/邮费"),
        12: FakeRepoRow(12, "问题B", "答案B", "商品FAQ > 退换货", "退货政策/条件"),
        13: FakeRepoRow(13, "问题C", "答案C", "商品FAQ > 退换货", "发票/抬头"),
    }
    _patch_repo(monkeypatch, rows)      # 99 不在 MySQL:候选缺行应被跳过
    fake_stack.store = FakeStore(hybrid=[(11, 0.05), (12, 0.04), (13, 0.03), (99, 0.02)])
    fake_stack.reranker = FakeReranker(ranked=[(0, 0.41234), (2, 0.9), (1, 0.5)])   # 乱序(上游排名序)
    out = json.loads(await fake_stack.tool().ainvoke({"keyword": "邮费多少钱"}))

    assert set(out) == {"results"}                                # 命中不带 hint
    items = out["results"]
    assert [i["n"] for i in items] == [1, 3, 2]                   # interleave_first_last(3) = [1,3,2]
    assert [i["chunk_id"] for i in items] == [13, 11, 12]         # 分数降序 13>12>11;n 随条目走
    assert set(items[0]) == {"n", "chunk_id", "section_path",
                             "question", "answer", "category", "score"}
    assert items[0]["score"] == 0.9 and items[0]["section_path"] == "发票/抬头"
    assert items[1]["score"] == 0.4123                            # round(score, 4)
    assert items[1]["question"] == "问题A" and items[1]["category"] == "商品FAQ > 退换货"
    # 重排收到的 documents = 候选 id 对应的证据文本(build_vector_text 三格拼接,缺行 99 不进)
    assert fake_stack.reranker.calls == [{
        "query": "标准问法",
        "documents": ["商品FAQ > 退换货\n问题A\n答案A", "商品FAQ > 退换货\n问题B\n答案B",
                      "商品FAQ > 退换货\n问题C\n答案C"],
        "top_n": 3,
    }]
    assert fake_stack.sink.calls == []                            # 正常命中不落池
    # 两次 hybrid 调用(工具回查取候选路 + 检索器内部路)同参对齐
    assert len(fake_stack.store.calls) == 2
    assert fake_stack.store.calls[0] == fake_stack.store.calls[1]
    assert fake_stack.store.calls[0]["top_k"] == 5                # max(hybrid_candidates, faq_top_k)


async def test_synonyms_only_in_bm25_query(fake_stack, monkeypatch):
    """bm25 路 query_text = normalized + synonyms 空格拼接;dense 路向量由 normalized 生成;
    用户原话不进任何检索路。"""
    _patch_repo(monkeypatch, {})
    fake_stack.rewriter = FakeRewriter(normalized="标准问法", synonyms=["同义A", "同义B"])
    fake_stack.store = FakeStore(hybrid=[])                       # 零召回即可,观测点在入参
    await fake_stack.tool().ainvoke({"keyword": "口语原话"})
    assert fake_stack.embedder.texts == [["标准问法"]]             # dense 路向量由 normalized 生成
    assert len(fake_stack.store.calls) == 2
    for call in fake_stack.store.calls:
        assert call["query_text"] == "标准问法 同义A 同义B"        # 同义词只进 BM25 文本


async def test_rewrite_timeout_degrades_and_retrieval_continues(monkeypatch):
    """改写 LLM 挂住 → 改写自己的超时降级为原话,检索照常走完(不再整段被取消)。

    观测点:results 非空、dense 用原话(embedder.texts)、不落池、总耗时 < 1s
    (SlowRewriter 睡 1s,说明确实在 rewrite_timeout_seconds=0.05 处被掐断)。"""
    _patch_repo(monkeypatch, {11: FakeRepoRow(11, "问", "答", "类")})
    stack = FakeStack(settings=_stub_settings(rewrite_timeout_seconds=0.05),
                      rewriter=SlowRewriter())
    stack.store = FakeStore(hybrid=[(11, 0.05)])
    stack.reranker = FakeReranker(ranked=[(0, 0.9)])
    started = time.monotonic()
    out = json.loads(await stack.tool().ainvoke({"keyword": "邮费多少钱"}))
    elapsed = time.monotonic() - started
    assert out["results"]
    assert stack.embedder.texts == [["邮费多少钱"]]               # 原话驱动 dense
    assert stack.sink.calls == []                                 # 不入池
    assert elapsed < 1


async def test_retrieval_gate_low_score(fake_stack, monkeypatch):
    """rerank top1 分数 < 阈值 → results=[]、hint 含「证据不足」、
    sink 被调 source=retrieval_low_conf,reason 带分数与阈值,conversation_id 闭包绑定。"""
    _patch_repo(monkeypatch, {11: FakeRepoRow(11, "问", "答", "类")})
    fake_stack.store = FakeStore(hybrid=[(11, 0.05)])
    fake_stack.reranker = FakeReranker(ranked=[(0, 0.2)])         # top1 0.2 < 0.5
    out = json.loads(await fake_stack.tool().ainvoke({"keyword": "邮费多少钱"}))
    assert out == {"results": [], "hint": HINT_GATE}
    assert "证据不足" in out["hint"]
    assert fake_stack.sink.calls == [{
        "raw_question": "邮费多少钱", "source": "retrieval_low_conf",
        "reason": "重排 top1 分数 0.200 低于阈值 0.5", "conversation_id": "c-1",
        "original_question": None,      # 未传 user_message(旧调用形态)→ 该栏为 NULL
        "retrieved_chunks": [{"n": 1, "chunk_id": 11, "section_path": None,
                              "question": "问", "answer": "答", "score": 0.2}],
    }]


async def test_gate_pool_includes_top5_snapshot(fake_stack, monkeypatch):
    """低分落池时 sink 收到召回快照:按排名 n 升序取前 5、只留审核页六字段
    (category 掉),分数与 section_path 原样可查——审核页据此区分「真缺知识」与
    「有知识没检到」。"""
    rows = {cid: FakeRepoRow(cid, f"问题{cid}", f"答案{cid}", "商品FAQ > 退换货",
                             f"退货政策/段{cid}") for cid in range(11, 17)}
    _patch_repo(monkeypatch, rows)
    fake_stack.settings = _stub_settings(faq_top_k=6, hybrid_candidates=6)
    fake_stack.store = FakeStore(hybrid=[(cid, 0.05) for cid in range(11, 17)])
    fake_stack.reranker = FakeReranker(ranked=[(i, 0.4 - i * 0.05) for i in range(6)])
    out = json.loads(await fake_stack.tool().ainvoke({"keyword": "邮费多少钱"}))
    assert out == {"results": [], "hint": HINT_GATE}              # top1 0.4 < 0.5 落池
    (call,) = fake_stack.sink.calls
    assert call["retrieved_chunks"] == [
        {"n": n, "chunk_id": 10 + n, "section_path": f"退货政策/段{10 + n}",
         "question": f"问题{10 + n}", "answer": f"答案{10 + n}", "score": round(0.4 - (n - 1) * 0.05, 4)}
        for n in range(1, 6)                                      # 6 条只留前 5
    ]


async def test_zero_recall_pools_with_empty_snapshot(fake_stack, monkeypatch):
    """零召回(retrieved_chunks=None,不是 [])——那一轮没检到任何片段,审核页
    语义区别于「检到了但没留下」;落池其余参数不变。"""
    _patch_repo(monkeypatch, {})
    fake_stack.store = FakeStore(hybrid=[])
    out = json.loads(await fake_stack.tool().ainvoke({"keyword": "外星商品怎么退"}))
    assert out == {"results": [], "hint": HINT_GATE}
    (call,) = fake_stack.sink.calls
    assert call["retrieved_chunks"] is None


async def test_gate_pools_user_message_as_original_question(fake_stack, monkeypatch):
    """G4 两栏留存:落池行 raw_question 仍是模型蒸馏出的工具 keyword,user_message
    (用户原话)经 keyword-only 参数落 original_question——补知识时看得到用户当时怎么问的。"""
    _patch_repo(monkeypatch, {11: FakeRepoRow(11, "问", "答", "类")})
    fake_stack.store = FakeStore(hybrid=[(11, 0.05)])
    fake_stack.reranker = FakeReranker(ranked=[(0, 0.2)])         # 低分闸
    out = json.loads(await fake_stack.tool(user_message="能帮我代写论文吗")
                     .ainvoke({"keyword": "代写论文"}))
    assert out == {"results": [], "hint": HINT_GATE}
    (call,) = fake_stack.sink.calls
    assert call["raw_question"] == "代写论文"                      # 工具 keyword 原样
    assert call["original_question"] == "能帮我代写论文吗"          # 用户原话另存


async def test_gate_without_user_message_keeps_original_question_none(fake_stack, monkeypatch):
    """兼容断言:不传 user_message(旧调用形态)→ sink 收到 original_question=None,
    其余四参行为不变,闸照常拒答。"""
    _patch_repo(monkeypatch, {})
    fake_stack.store = FakeStore(hybrid=[])                        # 零召回闸
    out = json.loads(await fake_stack.tool().ainvoke({"keyword": "代写论文"}))
    assert out == {"results": [], "hint": HINT_GATE}
    (call,) = fake_stack.sink.calls
    assert call["raw_question"] == "代写论文"
    assert call["original_question"] is None


async def test_zero_recall_also_pools(fake_stack, monkeypatch):
    """检索空(真零候选)→ results=[]、sink 被调(reason=检索零召回);零候选不外呼重排。"""
    _patch_repo(monkeypatch, {})
    fake_stack.store = FakeStore(hybrid=[])
    out = json.loads(await fake_stack.tool().ainvoke({"keyword": "外星商品怎么退"}))
    assert out == {"results": [], "hint": HINT_GATE}
    (call,) = fake_stack.sink.calls
    assert call["source"] == "retrieval_low_conf" and call["reason"] == "检索零召回"
    assert call["raw_question"] == "外星商品怎么退"
    assert fake_stack.reranker.calls == []


async def test_drift_does_not_pool(fake_stack, monkeypatch, caplog):
    """Milvus 有候选但 MySQL 全缺行 = 两库漂移,不是知识缺口:
    drift hint、不落池、不白跑重排,并留 ERROR 日志点名重建。"""
    _patch_repo(monkeypatch, {})                                  # 回查必空
    fake_stack.store = FakeStore(hybrid=[(11, 0.05)])
    with caplog.at_level(logging.ERROR, logger="app.tools.knowledge"):
        out = json.loads(await fake_stack.tool().ainvoke({"keyword": "邮费多少钱"}))
    assert out == {"results": [], "hint": HINT_DRIFT}
    assert fake_stack.sink.calls == []                            # 漂移不落池
    assert fake_stack.reranker.calls == []                        # 缺行,不白跑重排
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert any("索引漂移" in r.getMessage() for r in errors)


async def test_drift_hint_is_distinct():
    """三条 hint 各司其职(空词 / 闸拦 / 漂移);漂移文案不夹带闸或兜底禁令措辞。"""
    hints = [knowledge_mod._HINT_MISS, knowledge_mod._HINT_GATE, knowledge_mod._HINT_DRIFT]
    assert len(set(hints)) == 3
    assert "一般规则" not in knowledge_mod._HINT_DRIFT
    assert "【无法回答】" not in knowledge_mod._HINT_DRIFT


async def test_category_filter_forwarded(fake_stack, monkeypatch):
    """category 入参透传给两路 hybrid 调用;空串 → None(store 侧才不拼 expr)。"""
    _patch_repo(monkeypatch, {11: FakeRepoRow(11, "问", "答", "退货政策")})
    fake_stack.store = FakeStore(hybrid=[(11, 0.05)])
    fake_stack.reranker = FakeReranker(ranked=[(0, 0.9)])
    await fake_stack.tool().ainvoke({"keyword": "邮费", "category": "退货政策"})
    assert [c["category"] for c in fake_stack.store.calls] == ["退货政策", "退货政策"]

    fresh = FakeStack(store=FakeStore(hybrid=[(11, 0.05)]),
                      reranker=FakeReranker(ranked=[(0, 0.9)]))
    await fresh.tool().ainvoke({"keyword": "邮费"})
    assert [c["category"] for c in fresh.store.calls] == [None, None]


async def test_empty_keyword_guard_unchanged(fake_stack):
    """空 keyword → 未命中文案 JSON;不外呼(改写/embed/store/rerank)不落池。"""
    out = json.loads(await fake_stack.tool().ainvoke({"keyword": "   "}))
    assert out == {"results": [], "hint": HINT_MISS}
    assert fake_stack.sink.calls == []
    assert fake_stack.rewriter.seen == [] and fake_stack.embedder.texts == []
    assert fake_stack.store.calls == [] and fake_stack.reranker.calls == []


async def test_gate_without_sink_still_refuses(fake_stack, monkeypatch):
    """low_conf_sink=None(ch01/单测形态)→ 闸照常拒答,不因缺 sink 炸。"""
    _patch_repo(monkeypatch, {11: FakeRepoRow(11, "问", "答", "类")})
    fake_stack.store = FakeStore(hybrid=[(11, 0.05)])
    fake_stack.reranker = FakeReranker(ranked=[(0, 0.2)])
    tool = make_query_faq(FakeSessionFactory(), fake_stack.settings,
                          embedder=fake_stack.embedder, store=fake_stack.store,
                          reranker=fake_stack.reranker, rewriter=fake_stack.rewriter,
                          low_conf_sink=None)
    out = json.loads(await tool.ainvoke({"keyword": "邮费多少钱"}))
    assert out == {"results": [], "hint": HINT_GATE}
