# tests/test_milvus_store.py
"""Milvus 集合封装:自动建集合/upsert 幂等(同 pk 覆盖不重复)/search 保序/清理。"""
import pytest

from app.knowledge.milvus_store import KnowledgeVectorStore

pytestmark = pytest.mark.integration

DIM = 8  # 测试用小维度,集合封装与维度无关


@pytest.fixture
async def store(milvus_client):
    client, collection = milvus_client
    s = KnowledgeVectorStore(client, collection, dim=DIM)
    await s.ensure_collection()
    return s


def vec(seed: float) -> list[float]:
    # 方向随 seed 变化(COSINE 只看方向):若用 [seed]*DIM,所有向量彼此平行、
    # 相似度恒 1.0,排序退化成任意序,测不出「最相似排前」。
    return [seed, 1.0 - seed] + [0.0] * (DIM - 2)


async def test_ensure_collection_idempotent(store):
    await store.ensure_collection()          # 再来一次不炸
    assert await store.count() == 0


async def test_upsert_overwrites_same_pk(store):
    await store.upsert([1], [vec(0.9)])
    await store.upsert([1], [vec(0.1)])      # 同 pk 重插:覆盖,不产生重复行
    assert await store.count() == 1
    hits = await store.search_ids(vec(0.1), top_k=3)
    assert hits == [1]


async def test_search_returns_ranked_ids(store):
    await store.upsert([1, 2, 3], [vec(0.1), vec(0.9), vec(0.5)])
    hits = await store.search_ids(vec(0.9), top_k=2)
    assert hits == [2, 3]                    # 相似度 1.0/0.78/0.22 确定,完整钉保序


async def test_upsert_mismatched_lengths_raise(store):
    with pytest.raises(ValueError):
        await store.upsert([1, 2], [vec(0.1)])   # 长度不齐:zip 静默截断的前置炸点
    assert await store.count() == 0              # raise 先于任何写入


async def test_search_empty_collection(store):
    assert await store.search_ids(vec(0.5), top_k=3) == []


async def test_drop(store, milvus_client):
    client, collection = milvus_client
    await store.drop()
    assert not await client.has_collection(collection)
