# app/knowledge/reranker.py
"""SiliconFlow 重排客户端(ch04):bge-reranker-v2-m3 走 /v1/rerank,与 embed 同厂同 key。

异常不吞:HTTP 失败直接抛,由调用方(工具层 ToolRegistry / 评估脚本)兜底。
唯一构造处 get_reranker,按 (base_url, api_key, model) 模块级缓存(ch03 挂账 #1 同款)。
冒烟钉形态(2026-10-03 真调 200):{"results": [{"index": 0, "document": null,
"relevance_score": 0.1777...}, ...], "meta": {...}}——index 为入参 documents 下标,
relevance_score 在 0~1;返回按上游排名序透传,不本地重排。
"""
import httpx

from app.core.config import Settings

__all__ = ["SiliconFlowReranker", "get_reranker"]

_CACHE: dict[tuple[str, str, str], "SiliconFlowReranker"] = {}


class SiliconFlowReranker:
    def __init__(self, base_url: str, api_key: str, model: str,
                 client: httpx.AsyncClient | None = None, timeout: float = 30.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._client = client or httpx.AsyncClient(
            headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout)

    async def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:   # 空文档不发请求(集合空时无意义外呼)
            return []
        resp = await self._client.post(f"{self._base_url}/rerank", json={
            "model": self._model, "query": query, "documents": documents, "top_n": top_n,
        })
        resp.raise_for_status()
        return [(int(r["index"]), float(r["relevance_score"])) for r in resp.json().get("results", [])]


def get_reranker(settings: Settings) -> SiliconFlowReranker:
    key = (settings.embed_base_url, settings.embed_api_key, settings.rerank_model)
    if key not in _CACHE:
        _CACHE[key] = SiliconFlowReranker(
            base_url=settings.embed_base_url, api_key=settings.embed_api_key,
            model=settings.rerank_model)
    return _CACHE[key]
