# app/knowledge/reranker.py
"""SiliconFlow 重排客户端(ch04):bge-reranker-v2-m3 走 /v1/rerank,与 embed 同厂同 key。

异常不吞:HTTP 失败直接抛,由调用方(工具层 ToolRegistry / 评估脚本)兜底。
唯一构造处 get_reranker,按 (base_url, api_key, model) 模块级缓存(ch03 挂账 #1 同款)。
坏包体不静默:HTTP 200 但 results 缺失/非数组/条目类型错/index 越界或重复/分数非数值 →
RerankInvalidError(同厂 embeddings 有 200 假成功先例);仅「results 为空数组」是合法无匹配,
返回 []。调用方(检索闸/评估)据此区分「上游坏了」与「真无匹配」,不落假低置信/假零分。
测试注意:进程级缓存 dict 须 monkeypatch 置空以隔离,防跨事件循环复用。
冒烟钉形态(2026-10-03 真调 200):{"results": [{"index": 0, "document": null,
"relevance_score": 0.1777...}, ...], "meta": {...}}——index 为入参 documents 下标,
relevance_score 在 0~1;返回按上游排名序透传,不本地重排。
"""
import httpx

from app.core.config import Settings

__all__ = ["RerankInvalidError", "SiliconFlowReranker", "get_reranker"]

_CACHE: dict[tuple[str, str, str], "SiliconFlowReranker"] = {}


class RerankInvalidError(RuntimeError):
    """上游 /v1/rerank 返回 200 但包体非法,当次失败(不缺省为空结果)。

    触发:顶层 results 非数组、条目非对象、index/relevance_score 缺失或不可数值化、
    index 越界 [0, len(documents)) 或重复。与 embeddings.EmbeddingInvalidError 同策略。
    """


def _brief(obj: object, limit: int = 120) -> str:
    """坏包体进日志前的单行截断摘要。"""
    text = repr(obj).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "..."


def _parse_results(payload: object, n_docs: int) -> list[tuple[int, float]]:
    """严格校验并映射上游 results;不合形即抛 RerankInvalidError(消息带实际形态摘要)。"""
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise RerankInvalidError(f"顶层 results 非数组: {_brief(payload)}")
    out: list[tuple[int, float]] = []
    seen: set[int] = set()
    for i, item in enumerate(payload["results"]):
        if not isinstance(item, dict):
            raise RerankInvalidError(f"第 {i} 条非对象: {_brief(item)}")
        try:
            index = int(item["index"])
            score = float(item["relevance_score"])
        except (KeyError, TypeError, ValueError):
            raise RerankInvalidError(f"第 {i} 条 index/relevance_score 非法: {_brief(item)}") from None
        if not 0 <= index < n_docs:
            raise RerankInvalidError(f"第 {i} 条 index 越界: {index} 不在 [0, {n_docs})")
        if index in seen:
            raise RerankInvalidError(f"第 {i} 条 index 重复: {index}")
        seen.add(index)
        out.append((index, score))
    return out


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
        return _parse_results(resp.json(), len(documents))


def get_reranker(settings: Settings) -> SiliconFlowReranker:
    key = (settings.embed_base_url, settings.embed_api_key, settings.rerank_model)
    if key not in _CACHE:
        _CACHE[key] = SiliconFlowReranker(
            base_url=settings.embed_base_url, api_key=settings.embed_api_key,
            model=settings.rerank_model)
    return _CACHE[key]
