# app/knowledge/milvus_store.py
"""Milvus 集合封装(ch04 v2 schema):五字段 + BM25 Function,只懂向量与过滤不懂业务。

v2 五字段:id INT64 pk / text VARCHAR(chinese analyzer)/ sparse_vector SPARSE_FLOAT_VECTOR
(BM25 Function 从 text 服务端生成)/ vector FLOAT_VECTOR(dim)/ category VARCHAR(过滤面)。

关键约定:
- 写路径一律 upsert_full(官方文档:insert 不查重 pk 会产生重复行,覆盖语义必须 upsert);
  payload 不含 sparse_vector——带 BM25 Function 的集合该字段服务端生成,客户端写会被拒收。
- BM25 路检索 data 直接喂原始查询文本(服务端现场编码),不需要客户端算稀疏向量。
- dense 检索(search_ids/search_with_scores,ch03 消费方沿用)在 v2 schema 下照常工作。
- 集合已存在但缺 text/sparse_vector(ch03 旧 schema)→ SchemaMismatchError fail-fast:
  不做在线双 schema(在线迁移成本高于 rebuild,且双 schema 会让检索语义分叉),提示 --rebuild。
- consistency_level=Strong:默认 Bounded 下写入后立刻 query/search 读不到数据(实测空结果),
  本仓量级小,强一致换确定性读己之写(测试与 Phase B 断言、rebuild 后紧接检索都依赖这一点)。
"""
from pymilvus import AnnSearchRequest, AsyncMilvusClient, DataType, Function, FunctionType, RRFRanker

__all__ = ["KnowledgeVectorStore", "SchemaMismatchError"]


class SchemaMismatchError(RuntimeError):
    """集合存在但不是 ch04 五字段 schema(缺 text):必须 rebuild,不能在线双 schema。"""


def _category_expr(category: str | None) -> str | None:
    """category 过滤 expr;None → 不过滤。

    值是 expr 内的字符串字面量:反斜杠与双引号必须转义,否则值里带引号会炸 expr 语法
    (可单测:cat"egory → category == "cat\"egory")。
    """
    if category is None:
        return None
    escaped = category.replace("\\", "\\\\").replace('"', '\\"')
    return f'category == "{escaped}"'


class KnowledgeVectorStore:
    def __init__(self, client: AsyncMilvusClient, collection: str, dim: int) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim

    async def ensure_collection(self) -> None:
        if await self.client.has_collection(self.collection):
            await self._assert_v2_schema()
            return
        schema = AsyncMilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
        # max_length 单位是 UTF-8 字节不是字符(实测 700 汉字=2100 字节被拒,MilvusException code=1100);
        # 4000 字节 ≈ 1300+ 汉字,覆盖 chunker 最坏情况(chunk_max_chars+overlap ≈ 580 字符答案 + category
        # + questions 行)2.2x;当前语料 build_vector_text 峰值 603 字节。超长不预写校验:服务端拒收报错可见。
        schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=4000,
                         enable_analyzer=True, analyzer_params={"type": "chinese"})
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=self.dim)
        # category 同为字节语义:现语料最长 36 字节,255 留足余量
        schema.add_field(field_name="category", datatype=DataType.VARCHAR, max_length=255)
        # BM25 Function:输入恰 1 个 VARCHAR(text)→ 输出 1 个 SPARSE_FLOAT_VECTOR,服务端写 sparse_vector
        schema.add_function(Function(name="text_bm25", function_type=FunctionType.BM25,
                                     input_field_names="text", output_field_names="sparse_vector"))
        index_params = AsyncMilvusClient.prepare_index_params()
        index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
        index_params.add_index(field_name="sparse_vector", index_type="SPARSE_INVERTED_INDEX",
                               metric_type="BM25")
        await self.client.create_collection(self.collection, schema=schema,
                                            index_params=index_params, consistency_level="Strong")

    async def _assert_v2_schema(self) -> None:
        desc = await self.client.describe_collection(self.collection)
        names = {f["name"] for f in desc.get("fields", [])}
        if "text" not in names or "sparse_vector" not in names:
            raise SchemaMismatchError(
                f"集合 {self.collection} 是 ch03 旧 schema(缺 text/sparse_vector),"
                "请跑 build_knowledge --rebuild 重建后再用(ch04 schema 不兼容,不做在线迁移)")

    async def upsert_full(self, ids: list[int], texts: list[str],
                          vectors: list[list[float]], categories: list[str]) -> None:
        """全字段 upsert(id/text/vector/category);sparse 不写——服务端 BM25 Function 从 text 生成。"""
        if not (len(ids) == len(texts) == len(vectors) == len(categories)):
            # zip 对不齐的列表会静默截断漏写:配 backfill 即「done 但检索不到」的静默损坏,必须显式炸
            raise ValueError(
                f"ids/texts/vectors/categories 长度不齐: "
                f"{len(ids)}/{len(texts)}/{len(vectors)}/{len(categories)}")
        if not ids:
            return
        await self.client.upsert(self.collection, data=[
            {"id": i, "text": t, "vector": v, "category": c}
            for i, t, v, c in zip(ids, texts, vectors, categories)
        ])

    async def search_ids(self, vector: list[float], top_k: int) -> list[int]:
        """dense 单路(ch03 消费方沿用),v2 schema 下照常工作。"""
        return [i for i, _ in await self.search_with_scores(vector, top_k)]

    async def search_with_scores(self, vector: list[float], top_k: int) -> list[tuple[int, float]]:
        """dense 单路带相似度分(COSINE 下越大越相似)。"""
        results = await self.client.search(self.collection, data=[vector],
                                           anns_field="vector", limit=top_k)
        return self._hits(results)

    async def search_dense_ids(self, vector: list[float], top_k: int,
                               category: str | None = None) -> list[tuple[int, float]]:
        """dense 单路(ch04 新消费方形态):带分与可选 category 过滤。"""
        results = await self._search(data=[vector], anns_field="vector",
                                     search_params={"metric_type": "COSINE"},
                                     limit=top_k, category=category)
        return self._hits(results)

    async def search_bm25_ids(self, query_text: str, top_k: int,
                              category: str | None = None) -> list[tuple[int, float]]:
        """BM25 单路:data 直接喂原始查询文本,服务端 BM25 Function 现场编码成稀疏向量。"""
        results = await self._search(data=[query_text], anns_field="sparse_vector",
                                     search_params={"metric_type": "BM25"},
                                     limit=top_k, category=category)
        return self._hits(results)

    async def hybrid_search_ids(self, query_text: str, query_vector: list[float], top_k: int,
                                category: str | None = None,
                                candidates: int = 50) -> list[tuple[int, float]]:
        """dense + BM25 两路各取 candidates → RRFRanker(k=60) 融合取 top_k。

        候选上限 2×candidates(两路各 candidates 进 RRF):top_k ≤ candidates 时候选数有保证;超过时按实际上限降级不报错(T6 retriever 依赖此语义)
        (T6/T9 均 50 ≥ faq_top_k 上限 10,安全)。category 非空时两路各带同一 expr
        (AnnSearchRequest 的 expr 与单路 search 的 filter 互不相通,每路独立过滤)。
        """
        expr = _category_expr(category)
        reqs = [
            AnnSearchRequest(data=[query_vector], anns_field="vector",
                             param={"metric_type": "COSINE"}, limit=candidates, expr=expr),
            AnnSearchRequest(data=[query_text], anns_field="sparse_vector",
                             param={"metric_type": "BM25"}, limit=candidates, expr=expr),
        ]
        results = await self.client.hybrid_search(self.collection, reqs=reqs,
                                                  ranker=RRFRanker(k=60), limit=top_k)
        return self._hits(results)

    async def _search(self, *, data, anns_field: str, search_params: dict, limit: int,
                      category: str | None):
        """单路 search:category 非空带 filter(client.search 的参数名是 filter,非 expr)。"""
        kwargs: dict = {}
        expr = _category_expr(category)
        if expr is not None:
            kwargs["filter"] = expr
        return await self.client.search(self.collection, data=data, anns_field=anns_field,
                                        search_params=search_params, limit=limit, **kwargs)

    @staticmethod
    def _hits(results) -> list[tuple[int, float]]:
        return [(int(hit["id"]), float(hit["distance"])) for hit in results[0]] if results else []

    async def count(self) -> int:
        # count(*) 下推 Milvus,不拉全量 id 再 len(挂账 #2:旧实现 output_fields=["id"] 全捞)
        rows = await self.client.query(self.collection, filter="id >= 0",
                                       output_fields=["count(*)"])
        return int(rows[0]["count(*)"]) if rows else 0

    async def drop(self) -> None:
        if await self.client.has_collection(self.collection):
            await self.client.drop_collection(self.collection)
