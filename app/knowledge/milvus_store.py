# app/knowledge/milvus_store.py
"""Milvus 集合封装:极简 schema {id INT64 pk, vector FLOAT_VECTOR}——只懂向量不懂业务。

关键约定:写路径一律 upsert(官方文档:insert 不查重 pk 会产生重复行,覆盖语义必须 upsert);
检索只拿 id 列表,原文回查 MySQL(spec §2 方案 A,权威源落地)。
"""
from pymilvus import AsyncMilvusClient

__all__ = ["KnowledgeVectorStore"]


class KnowledgeVectorStore:
    def __init__(self, client: AsyncMilvusClient, collection: str, dim: int) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim

    async def ensure_collection(self) -> None:
        if not await self.client.has_collection(self.collection):
            # 快速路径: pk "id" + FLOAT_VECTOR "vector",COSINE,显式 id(非 auto_id)
            # consistency_level=Strong:默认 Bounded 下写入后立刻 query/search 读不到
            # 数据(实测空结果),本仓量级小,强一致换确定性读己之写(测试与 Phase B
            # 断言、T13 rebuild 后紧接检索都依赖这一点)。在线代价:T13 每次 search_ids
            # 都付 Strong 确定性溢价,本仓量级可接受。
            await self.client.create_collection(
                self.collection,
                dimension=self.dim,
                primary_field_name="id",
                id_type="int",
                vector_field_name="vector",
                metric_type="COSINE",
                auto_id=False,
                consistency_level="Strong",
            )

    async def upsert(self, ids: list[int], vectors: list[list[float]]) -> None:
        if len(ids) != len(vectors):
            # zip 对不齐的列表会静默截断漏写:配 T9 backfill 即「done 但检索不到」的静默损坏,必须显式炸
            raise ValueError(f"ids/vectors 长度不齐: {len(ids)} != {len(vectors)}")
        if not ids:
            return
        await self.client.upsert(self.collection, data=[
            {"id": i, "vector": v} for i, v in zip(ids, vectors)
        ])

    async def search_ids(self, vector: list[float], top_k: int) -> list[int]:
        results = await self.client.search(self.collection, data=[vector], limit=top_k)
        return [int(hit["id"]) for hit in results[0]] if results else []

    async def search_with_scores(self, vector: list[float], top_k: int) -> list[tuple[int, float]]:
        """检索自测用:同 search_ids,额外带回相似度分(COSINE 下越大越相似)。"""
        results = await self.client.search(self.collection, data=[vector], limit=top_k)
        return [(int(hit["id"]), float(hit["distance"])) for hit in results[0]] if results else []

    async def count(self) -> int:
        rows = await self.client.query(self.collection, filter="id >= 0", output_fields=["id"])
        return len(rows)

    async def drop(self) -> None:
        if await self.client.has_collection(self.collection):
            await self.client.drop_collection(self.collection)
