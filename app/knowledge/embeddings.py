# app/knowledge/embeddings.py
"""嵌入模型唯一构造处(spec 对标 core/llm.py 的地位)。

SiliconFlow OpenAI 兼容 /embeddings + BAAI/bge-m3(固定 1024 维)。
已知坑:该服务偶发 HTTP 200 但返回空/非法向量(第三方集成报告)——
embed_texts 统一校验维度与非空,坏向量抛 EmbeddingInvalidError 让调用方当批失败走重跑闭环。
check_embedding_ctx_length=False:第三方端点别走 tiktoken 预切分。
"""
from langchain_openai import OpenAIEmbeddings

from app.core.config import Settings

__all__ = ["EmbeddingInvalidError", "embed_texts", "get_embedder", "embed_query"]


class EmbeddingInvalidError(RuntimeError):
    """上游返回的向量缺维/为空/条数不齐,当批失败。"""


def get_embedder(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embed_model,
        api_key=settings.embed_api_key,
        base_url=settings.embed_base_url,
        check_embedding_ctx_length=False,
        timeout=60,  # 对齐 core/llm.py ChatOpenAI;缺省会落 openai SDK 默认 600s/次,在线热路径挂起风险
    )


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
