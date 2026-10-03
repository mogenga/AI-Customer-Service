# tests/test_reranker.py
"""SiliconFlow /v1/rerank 客户端:请求形态/结果序/坏包体严格校验/异常直抛;get_reranker 缓存。

冒烟钉形态(2026-10-03 真调 200):{"results":[{"index":0,"document":null,"relevance_score":0.1777...},...],"meta":{...}}
——index 为入参 documents 下标,relevance_score 0~1;本文件用 MockTransport 复刻该形态,不真外呼。
"""
import json
from contextlib import asynccontextmanager

import httpx
import pytest

from app.core.config import Settings
from app.knowledge.reranker import RerankInvalidError, SiliconFlowReranker, get_reranker


@asynccontextmanager
async def _client(handler):
    """MockTransport client 异步上下文:退出必 aclose,不留连接池。"""
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler),
                               base_url="https://api.siliconflow.cn/v1")
    try:
        yield client
    finally:
        await client.aclose()


def _settings_kwargs(**over):
    """封闭 Settings(仿 tests/test_knowledge_embeddings.py):_env_file=None 屏蔽 .env。"""
    kwargs = {
        "_env_file": None,
        "llm_base_url": "https://x",
        "llm_api_key": "k",
        "llm_model": "m",
        "embed_api_key": "sk-test",
    }
    kwargs.update(over)
    return kwargs


async def test_rerank_maps_index_and_score():
    """请求形态钉死(URL/model/query/documents/top_n);结果按上游序透传,不重排。"""

    def handler(request):
        assert str(request.url) == "https://api.siliconflow.cn/v1/rerank"  # 路径搞错时 MockTransport 不拦,必须显式钉
        body = json.loads(request.content)
        assert body["model"] == "BAAI/bge-reranker-v2-m3"
        assert body["query"] == "q"
        assert body["documents"] == ["a", "b"]
        assert body["top_n"] == 2
        return httpx.Response(200, json={"results": [
            {"index": 1, "document": None, "relevance_score": 0.9},
            {"index": 0, "document": None, "relevance_score": 0.2}]})

    async with _client(handler) as client:
        r = SiliconFlowReranker(base_url="https://api.siliconflow.cn/v1", api_key="k",
                                model="BAAI/bge-reranker-v2-m3", client=client)
        out = await r.rerank("q", ["a", "b"], top_n=2)
    assert out == [(1, 0.9), (0, 0.2)]  # 上游序即排名序:index 1 在前就原样返回


async def test_reranker_default_client_carries_auth_header():
    """不注入 client 时,自建 client 必须预置 Bearer 头(漏了真调 401,MockTransport 用例测不到)。"""
    r = SiliconFlowReranker(base_url="u", api_key="k", model="m")
    try:
        assert r._client.headers["Authorization"] == "Bearer k"
    finally:
        await r._client.aclose()  # 自建 client 由本用例负责关,不留连接池


async def test_rerank_empty_documents_short_circuits():
    async with _client(lambda req: pytest.fail("空文档不应外呼")) as client:
        r = SiliconFlowReranker(base_url="u", api_key="k", model="m", client=client)
        assert await r.rerank("q", [], top_n=5) == []


async def test_rerank_http_error_raises():
    """异常不吞:HTTP 失败直接抛,由调用方兜底。"""
    async with _client(lambda req: httpx.Response(500, text="boom")) as client:
        r = SiliconFlowReranker(base_url="u", api_key="k", model="m", client=client)
        with pytest.raises(httpx.HTTPStatusError):
            await r.rerank("q", ["a"], top_n=1)


async def test_rerank_empty_results_is_valid_no_match():
    """200 + results:[] 是合法「无匹配」,返回 [] 不抛(与坏包体区分)。"""
    async with _client(lambda req: httpx.Response(200, json={"results": []})) as client:
        r = SiliconFlowReranker(base_url="u", api_key="k", model="m", client=client)
        assert await r.rerank("q", ["a"], top_n=1) == []


@pytest.mark.parametrize("payload", [
    pytest.param({}, id="缺 results"),
    pytest.param({"results": None}, id="results=null"),
    pytest.param({"results": {"index": 0, "relevance_score": 0.5}}, id="results 非 list"),
    pytest.param({"results": ["x"]}, id="条目非对象"),
    pytest.param({"results": [{"relevance_score": 0.5}]}, id="缺 index"),
    pytest.param({"results": [{"index": 0}]}, id="缺 relevance_score"),
    pytest.param({"results": [{"index": 2, "relevance_score": 0.5}]}, id="index 越界"),
    pytest.param({"results": [{"index": 0, "relevance_score": 0.5},
                              {"index": 0, "relevance_score": 0.4}]}, id="index 重复"),
    pytest.param({"results": [{"index": 0, "relevance_score": "high"}]}, id="分数非数值"),
])
async def test_rerank_rejects_malformed_200_body(payload):
    """HTTP 200 但包体损坏 → RerankInvalidError(不得静默当空结果,否则假零召回/假低置信)。"""
    async with _client(lambda req: httpx.Response(200, json=payload)) as client:
        r = SiliconFlowReranker(base_url="u", api_key="k", model="m", client=client)
        with pytest.raises(RerankInvalidError) as ei:
            await r.rerank("q", ["a", "b"], top_n=2)
    assert str(ei.value)  # 消息带实际形态摘要,非空


def test_get_reranker_cached_per_key(monkeypatch):
    """唯一构造处按 (base_url, api_key, model) 模块级缓存(挂账#1 同款)。"""
    import app.knowledge.reranker as mod

    created = []

    class CountingReranker:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr(mod, "SiliconFlowReranker", CountingReranker)
    monkeypatch.setattr(mod, "_CACHE", {})

    s1 = Settings(**_settings_kwargs())
    assert mod.get_reranker(s1) is mod.get_reranker(s1)  # 同参数两次 → 同一实例
    assert len(created) == 1                             # 只构造一次
    assert created[0]["model"] == "BAAI/bge-reranker-v2-m3"        # 构造参数逐项钉,防缓存键与传参脱节
    assert created[0]["base_url"] == "https://api.siliconflow.cn/v1"

    s2 = Settings(**_settings_kwargs(embed_api_key="sk-other"))
    assert mod.get_reranker(s2) is not mod.get_reranker(s1)
    assert len(created) == 2                             # key 变 → 各建

    s3 = Settings(**_settings_kwargs(rerank_model="BAAI/other-reranker"))
    assert mod.get_reranker(s3) is not mod.get_reranker(s1)
    assert len(created) == 3                             # model 变 → 各建

    s4 = Settings(**_settings_kwargs(embed_base_url="https://other.example/v1"))
    assert mod.get_reranker(s4) is not mod.get_reranker(s1)
    assert len(created) == 4                             # base_url 变 → 各建
