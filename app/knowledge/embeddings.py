# app/knowledge/embeddings.py
"""嵌入模型唯一构造处(spec 对标 core/llm.py 的地位)。

SiliconFlow OpenAI 兼容 /embeddings + BAAI/bge-m3(固定 1024 维)。
已知坑:该服务偶发 HTTP 200 但返回空/非法向量(第三方集成报告)——
embed_texts 统一校验维度与非空,坏向量抛 EmbeddingInvalidError 让调用方当批失败走重跑闭环。
check_embedding_ctx_length=False:第三方端点别走 tiktoken 预切分。
get_embedder 按 (base_url, api_key, model) 进程级缓存(ch04 挂账 #1),热路径复用实例。
测试注意:进程级缓存 dict 须 monkeypatch 置空以隔离,防跨事件循环复用(与 reranker 同款)。
"""
from langchain_openai import OpenAIEmbeddings

from app.core.config import Settings

__all__ = ["EmbeddingInvalidError", "embed_texts", "get_embedder", "embed_query"]


class EmbeddingInvalidError(RuntimeError):
    """上游返回的向量缺维/为空/条数不齐,当批失败。"""


_EMBED_CACHE: dict[tuple[str, str, str], OpenAIEmbeddings] = {}


def get_embedder(settings: Settings) -> OpenAIEmbeddings:
    """唯一构造处按 (base_url, api_key, model) 进程级缓存(挂账 #1):热路径重复调用不再每请求重建。

    缓存只影响实例复用,签名与构造参数不变;换 key/模型/端点自然各建新实例。
    """
    key = (settings.embed_base_url, settings.embed_api_key, settings.embed_model)
    if key not in _EMBED_CACHE:
        _EMBED_CACHE[key] = OpenAIEmbeddings(
            model=settings.embed_model,
            api_key=settings.embed_api_key,
            base_url=settings.embed_base_url,
            check_embedding_ctx_length=False,
            timeout=60,  # 对齐 core/llm.py ChatOpenAI;缺省会落 openai SDK 默认 600s/次,在线热路径挂起风险
        )
    return _EMBED_CACHE[key]


async def embed_texts(embedder, texts: list[str], dim: int) -> list[list[float]]:
    """空 texts 直接返回 [] 不出网。"""
    vectors = await embedder.aembed_documents(list(texts))
    if len(vectors) != len(texts):
        raise EmbeddingInvalidError(f"向量条数不齐: 请求 {len(texts)} 得 {len(vectors)}")
    for i, v in enumerate(vectors):
        if not v or len(v) != dim:
            raise EmbeddingInvalidError(f"第 {i} 条向量非法: 维度 {len(v) if v else 0} != {dim}")
    return vectors


async def embed_query(embedder, text: str, dim: int) -> list[float]:
    return (await embed_texts(embedder, [text], dim))[0]
