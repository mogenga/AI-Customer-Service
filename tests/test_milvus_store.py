# tests/test_milvus_store.py
"""Milvus 集合封装 v2(ch04 五字段 schema):schema 形态/upsert_full 幂等/三路检索/清理。

单测(fake client,不出网)钉 create_collection 的 schema/索引/一致性形态、
SchemaMismatch fail-fast、category expr 转义与 upsert_full 载荷;
集成用例(真 Milvus)钉 v2 schema 下的全链路行为(dense/bm25/hybrid + 旧 schema 拒收)。
"""
import json

import pytest
from pymilvus import FunctionType, RRFRanker

from app.knowledge.milvus_store import KnowledgeVectorStore, SchemaMismatchError, _category_expr

DIM = 8  # 测试用小维度,集合封装与维度无关

_V2_FIELD_NAMES = ["id", "text", "sparse_vector", "vector", "category"]


# ── 单测:fake client 钉调用形态 ──

class FakeClient:
    """最小 fake:记录调用形态;has_collection/describe_collection 按预设脚本走。"""

    def __init__(self, exists: bool = False, describe: dict | None = None):
        self.calls: dict = {}
        self._exists = exists
        self._describe = describe or {}

    async def has_collection(self, name):
        return self._exists

    async def describe_collection(self, name):
        return self._describe

    async def create_collection(self, name, **kwargs):
        self.calls["create_collection"] = kwargs

    async def upsert(self, name, data):
        self.calls["upsert"] = {"name": name, "data": data}

    async def search(self, name, **kwargs):
        self.calls.setdefault("search", []).append(kwargs)
        return [[]]

    async def hybrid_search(self, name, **kwargs):
        self.calls["hybrid_search"] = kwargs
        return [[]]

    async def query(self, name, **kwargs):
        self.calls["query"] = kwargs
        return [{"count(*)": 0}]


def describe_v2() -> dict:
    return {"fields": [{"name": n} for n in _V2_FIELD_NAMES]}


@pytest.fixture
def fake_client():
    return FakeClient()


async def test_ensure_collection_creates_v2_schema(fake_client):
    """新集合:create_collection 带 schema(5 字段 + BM25 Function)+ 双索引 + Strong。"""
    store = KnowledgeVectorStore(fake_client, "c", 1024)
    await store.ensure_collection()
    kwargs = fake_client.calls["create_collection"]
    schema = kwargs["schema"]
    names = [f.name for f in schema.fields]  # pymilvus FieldSchema 实际属性是 name(field_name 恒 None)
    assert names == ["id", "text", "sparse_vector", "vector", "category"]
    assert schema.functions and schema.functions[0].type == FunctionType.BM25
    assert kwargs["consistency_level"] == "Strong"
    # CollectionSchema 无 dict(),enable_dynamic_field/auto_id 是裸属性
    assert schema.enable_dynamic_field is False
    assert schema.auto_id is False
    index_params = kwargs["index_params"]
    # IndexParams 是 list 子类,元素 IndexParam 无 metric_type 属性(dict 形 repr 也有迷惑性),
    # 走 to_dict() 取值;逐参数钉满 field_name/index_type/metric_type(双索引的 metric 决定 BM25 路可用性)
    assert [(d["field_name"], d["index_type"], d["metric_type"])
            for d in (e.to_dict() for e in index_params)] == [
        ("vector", "AUTOINDEX", "COSINE"),
        ("sparse_vector", "SPARSE_INVERTED_INDEX", "BM25"),
    ]


async def test_ensure_collection_text_field_chinese_analyzer(fake_client):
    """text 字段开 analyzer 且用 chinese 分词(止损点 2 的机制前提;pymilvus 把 analyzer_params 序列化成 JSON 串)。"""
    store = KnowledgeVectorStore(fake_client, "c", 8)
    await store.ensure_collection()
    text_field = fake_client.calls["create_collection"]["schema"].fields[1]
    assert text_field.name == "text"
    # max_length 是 UTF-8 字节不是字符(评审实证 700 汉字=2100 字节被拒),扩容 4000 防退回 2000
    assert text_field.params["max_length"] == 4000
    assert text_field.params["enable_analyzer"] is True
    assert json.loads(text_field.params["analyzer_params"]) == {"type": "chinese"}


async def test_ensure_collection_existing_v2_no_recreate():
    """集合已存在且是 v2:直接通过,不重复建。"""
    fake = FakeClient(exists=True, describe=describe_v2())
    await KnowledgeVectorStore(fake, "c", 8).ensure_collection()
    assert "create_collection" not in fake.calls


async def test_ensure_collection_old_schema_fail_fast():
    """ch03 旧 schema(快建 {id, vector}):ensure 抛 SchemaMismatchError 提示 --rebuild,不静默带病用。"""
    fake = FakeClient(exists=True, describe={"fields": [{"name": "id"}, {"name": "vector"}]})
    store = KnowledgeVectorStore(fake, "c", 8)
    with pytest.raises(SchemaMismatchError, match="--rebuild"):
        await store.ensure_collection()


def test_category_expr_escapes_quotes_and_backslashes():
    """category 值进 expr 是字符串字面量:双引号与反斜杠必须转义,否则 expr 注入/语法炸。"""
    assert _category_expr('cat"egory') == 'category == "cat\\"egory"'
    assert _category_expr("cat\\egory") == 'category == "cat\\\\egory"'
    assert _category_expr("退货政策") == 'category == "退货政策"'
    assert _category_expr(None) is None


async def test_upsert_full_payload_shape(fake_client):
    """upsert_full 写 id/text/vector/category 四键;sparse 不写(服务端 BM25 Function 从 text 生成)。"""
    store = KnowledgeVectorStore(fake_client, "c", 8)
    await store.upsert_full([1], ["退货政策\n邮费\n满99包邮。"], [[1.0, 0.0]], ["退货政策"])
    data = fake_client.calls["upsert"]["data"]
    assert data == [{"id": 1, "text": "退货政策\n邮费\n满99包邮。", "vector": [1.0, 0.0],
                     "category": "退货政策"}]


async def test_upsert_full_mismatched_lengths_raise(fake_client):
    """四列表任意不齐都显式炸(zip 静默截断会漏写),且 raise 先于任何写入。"""
    store = KnowledgeVectorStore(fake_client, "c", 8)
    with pytest.raises(ValueError):
        await store.upsert_full([1, 2], ["只一个"], [[0.1]], ["a"])
    with pytest.raises(ValueError):
        await store.upsert_full([1], ["a", "b"], [[0.1]], ["a"])
    with pytest.raises(ValueError):
        await store.upsert_full([1], ["a"], [[0.1]], ["a", "b"])
    assert "upsert" not in fake_client.calls


async def test_upsert_full_empty_noop(fake_client):
    """空批直接返回(Phase B 收尾批形态),不发请求。"""
    await KnowledgeVectorStore(fake_client, "c", 8).upsert_full([], [], [], [])
    assert "upsert" not in fake_client.calls


async def test_search_bm25_feeds_raw_query_text(fake_client):
    """止损点 1 的形态钉:BM25 路 data 直接喂原始查询文本,不是稀疏矩阵。"""
    store = KnowledgeVectorStore(fake_client, "c", 8)
    await store.search_bm25_ids("MH-LP100 猫砂盆", 2)
    kw = fake_client.calls["search"][-1]
    assert kw["data"] == ["MH-LP100 猫砂盆"]
    assert kw["anns_field"] == "sparse_vector"
    assert kw["search_params"]["metric_type"] == "BM25"
    assert kw["limit"] == 2


async def test_search_bm25_category_filter(fake_client):
    store = KnowledgeVectorStore(fake_client, "c", 8)
    await store.search_bm25_ids("q", 2, category='cat"egory')
    assert fake_client.calls["search"][-1]["filter"] == 'category == "cat\\"egory"'


async def test_hybrid_search_two_requests_rrf(fake_client):
    """hybrid:dense+sparse 两路各 limit=candidates,RRFRanker(k=60) 融合后取 top_k。"""
    store = KnowledgeVectorStore(fake_client, "c", 8)
    await store.hybrid_search_ids("猫砂盆", [1.0, 0.0], 3, candidates=50)
    kw = fake_client.calls["hybrid_search"]
    assert [r.anns_field for r in kw["reqs"]] == ["vector", "sparse_vector"]
    assert all(r.limit == 50 for r in kw["reqs"])
    assert isinstance(kw["ranker"], RRFRanker)
    # k 钉死:RRF k 漂移会改融合排序却无任何报错,isinstance 抓不住
    assert kw["ranker"].dict()["params"]["k"] == 60
    assert kw["limit"] == 3


async def test_hybrid_search_category_filter_both_legs(fake_client):
    """category 非空:两路 expr 各自独立携带(AnnSearchRequest 的 expr 与 client.search 的 filter 互不相通)。"""
    store = KnowledgeVectorStore(fake_client, "c", 8)
    await store.hybrid_search_ids("猫砂盆", [1.0, 0.0], 3, category="退货政策")
    reqs = fake_client.calls["hybrid_search"]["reqs"]
    assert all(r.expr == 'category == "退货政策"' for r in reqs)


async def test_count_uses_count_star_pushdown(fake_client):
    """挂账 #2:count 换 count(*) 下推,不再全量拉 id 再 len。"""
    store = KnowledgeVectorStore(fake_client, "c", 8)
    assert await store.count() == 0
    assert fake_client.calls["query"]["output_fields"] == ["count(*)"]


# ── 集成用例(真 Milvus) ──

def vec(seed: float) -> list[float]:
    # 方向随 seed 变化(COSINE 只看方向):若用 [seed]*DIM,所有向量彼此平行、
    # 相似度恒 1.0,排序退化成任意序,测不出「最相似排前」。
    return [seed, 1.0 - seed] + [0.0] * (DIM - 2)


@pytest.fixture
async def store(milvus_client):
    client, collection = milvus_client
    s = KnowledgeVectorStore(client, collection, dim=DIM)
    await s.ensure_collection()
    return s


@pytest.mark.integration
async def test_ensure_collection_idempotent(store):
    await store.ensure_collection()          # 再来一次不炸(v2 schema 校验通过)
    assert await store.count() == 0


@pytest.mark.integration
async def test_upsert_overwrites_same_pk(store):
    await store.upsert_full([1], ["退货政策\n邮费\n说明。"], [vec(0.9)], ["退货政策"])
    await store.upsert_full([1], ["退货政策\n邮费\n说明。"], [vec(0.1)], ["退货政策"])
    # 同 pk 重插:覆盖,不产生重复行
    assert await store.count() == 1
    hits = await store.search_ids(vec(0.1), top_k=3)
    assert hits == [1]


@pytest.mark.integration
async def test_search_returns_ranked_ids(store):
    await store.upsert_full([1, 2, 3], ["t1", "t2", "t3"],
                            [vec(0.1), vec(0.9), vec(0.5)], ["c"] * 3)
    hits = await store.search_ids(vec(0.9), top_k=2)
    assert hits == [2, 3]                    # 相似度 1.0/0.78/0.22 确定,完整钉保序


@pytest.mark.integration
async def test_upsert_mismatched_lengths_raise(store):
    with pytest.raises(ValueError):
        await store.upsert_full([1, 2], ["只一个"], [vec(0.1)], ["c"])  # 长度不齐的前置炸点
    assert await store.count() == 0              # raise 先于任何写入


@pytest.mark.integration
async def test_search_empty_collection(store):
    assert await store.search_ids(vec(0.5), top_k=3) == []


@pytest.mark.integration
async def test_full_roundtrip_hybrid_and_bm25(milvus_client):
    """真集合:全字段 upsert(不含 sparse)→ dense/bm25 单路 + hybrid RRF 各能检回;
    BM25 路对型号词「MH-LP100」命中(验收 2 的机制前提:chinese analyzer 不吞型号串)。
    不成立 → 停下问用户,不自行换 analyzer 方案。"""
    client, name = milvus_client
    store = KnowledgeVectorStore(client, name, 1024)
    await store.ensure_collection()
    vec_a, vec_b = [1.0] + [0.0] * 1023, [0.0] * 1023 + [1.0]
    await store.upsert_full(ids=[1, 2],
                            texts=["智能猫砂盆 Pro(型号 MH-LP100)\nApp 远程监控",
                                   "退货流程七步走"],
                            vectors=[vec_a, vec_b],
                            categories=["商品规格手册", "退货政策"])
    dense = await store.search_dense_ids(vec_a, 2)
    bm25 = await store.search_bm25_ids("MH-LP100 猫砂盆", 2)
    hybrid = await store.hybrid_search_ids("MH-LP100 猫砂盆", vec_a, 2)
    assert dense[0][0] == 1 and bm25[0][0] == 1 and hybrid[0][0] == 1
    cat = await store.hybrid_search_ids("猫砂盆", vec_b, 2, category="退货政策")
    assert cat == [] or cat[0][0] != 1       # category 过滤把规格手册挡掉


@pytest.mark.integration
async def test_bm25_single_path_category_filter(milvus_client):
    """BM25 单路的 expr 过滤:category 不匹配的行即使词项命中也被挡掉。"""
    client, name = milvus_client
    store = KnowledgeVectorStore(client, name, 1024)
    await store.ensure_collection()
    await store.upsert_full(ids=[1], texts=["智能猫砂盆(型号 MH-LP100)"],
                            vectors=[[1.0] + [0.0] * 1023], categories=["商品规格手册"])
    hits = await store.search_bm25_ids("MH-LP100", 2)
    assert hits and hits[0][0] == 1
    assert await store.search_bm25_ids("MH-LP100", 2, category="退货政策") == []


@pytest.mark.integration
async def test_category_expr_quoted_value_hits_real_parser(milvus_client):
    """_category_expr 的转义对真 expr 解析器闭环(单测只能钉字符串形态,解析合法性这里验):
    值同时含双引号与反斜杠的 category 能精确命中;换普通 category 查询时该行被挡掉
    (两行文本词项不相交,若 filter 被整个忽略,行 1 文本照样命中,==[] 断言即红)。"""
    client, name = milvus_client
    store = KnowledgeVectorStore(client, name, 1024)
    await store.ensure_collection()
    await store.upsert_full(ids=[1, 2],
                            texts=["猫砂盆型号目录", "退货流程说明"],
                            vectors=[[1.0] + [0.0] * 1023, [0.0] * 1023 + [1.0]],
                            categories=['cat"eg\\ory', "退货政策"])
    hits = await store.search_bm25_ids("猫砂盆", 2, category='cat"eg\\ory')
    assert [i for i, _ in hits] == [1]
    assert await store.search_bm25_ids("猫砂盆", 2, category="退货政策") == []


@pytest.mark.integration
async def test_schema_mismatch_fail_fast(milvus_client):
    """ch03 旧 schema(快建 {id, vector})→ ensure_collection 抛 SchemaMismatchError 提示 rebuild。"""
    client, name = milvus_client
    # 先用旧快速路径建一个 {id, vector} 集合,再 ensure → SchemaMismatchError,消息含「--rebuild」
    await client.create_collection(name, dimension=DIM, primary_field_name="id",
                                   id_type="int", vector_field_name="vector",
                                   metric_type="COSINE", auto_id=False)
    store = KnowledgeVectorStore(client, name, DIM)
    with pytest.raises(SchemaMismatchError, match="--rebuild"):
        await store.ensure_collection()


@pytest.mark.integration
async def test_drop(store, milvus_client):
    client, collection = milvus_client
    await store.drop()
    assert not await client.has_collection(collection)
