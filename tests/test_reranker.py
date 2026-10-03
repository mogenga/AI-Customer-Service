# tests/test_reranker.py
"""SiliconFlow /v1/rerank 客户端:请求形态/结果序/异常直抛;get_reranker 缓存。

冒烟钉形态(2026-10-03 真调 200):{"results":[{"index":0,"document":null,"relevance_score":0.1777...},...],"meta":{...}}
——index 为入参 documents 下标,relevance_score 0~1;本文件用 MockTransport 复刻该形态,不真外呼。
"""
import json

import httpx
import pytest

from app.core.config import Settings
from app.knowledge.reranker import SiliconFlowReranker, get_reranker


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://api.siliconflow.cn/v1")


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
    """请求形态钉死(URL/auth/model/query/documents/top_n);结果按上游序透传,不重排。"""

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

    r = SiliconFlowReranker(base_url="https://api.siliconflow.cn/v1", api_key="k",
                            model="BAAI/bge-reranker-v2-m3", client=_client(handler))
    out = await r.rerank("q", ["a", "b"], top_n=2)
    assert out == [(1, 0.9), (0, 0.2)]  # 上游序即排名序:index 1 在前就原样返回


async def test_reranker_default_client_carries_auth_header():
    """不注入 client 时,自建 client 必须预置 Bearer 头(漏了真调 401,MockTransport 用例测不到)。"""
    r = SiliconFlowReranker(base_url="u", api_key="k", model="m")
    assert r._client.headers["Authorization"] == "Bearer k"
    await r._client.aclose()  # 自建 client 由本用例负责关,不留连接池


async def test_rerank_empty_documents_short_circuits():
    r = SiliconFlowReranker(base_url="u", api_key="k", model="m",
                            client=_client(lambda req: pytest.fail("空文档不应外呼")))
    assert await r.rerank("q", [], top_n=5) == []


async def test_rerank_http_error_raises():
    """异常不吞:HTTP 失败直接抛,由调用方兜底。"""
    r = SiliconFlowReranker(base_url="u", api_key="k", model="m",
                            client=_client(lambda req: httpx.Response(500, text="boom")))
    with pytest.raises(httpx.HTTPStatusError):
        await r.rerank("q", ["a"], top_n=1)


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

    s2 = Settings(**_settings_kwargs(embed_api_key="sk-other"))
    assert mod.get_reranker(s2) is not mod.get_reranker(s1)
    assert len(created) == 2                             # key 变 → 各建

    s3 = Settings(**_settings_kwargs(rerank_model="BAAI/other-reranker"))
    assert mod.get_reranker(s3) is not mod.get_reranker(s1)
    assert len(created) == 3                             # model 变 → 各建
