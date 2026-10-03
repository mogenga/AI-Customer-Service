# tests/test_knowledge_embeddings.py
"""嵌入封装:构造参数指向 SiliconFlow;批量嵌入带 1024 维/非空校验(用 fake 不出网)。"""
import pytest

from app.core.config import Settings
from app.knowledge.embeddings import EmbeddingInvalidError, embed_query, embed_texts, get_embedder


def _settings_kwargs(**over):
    """封闭 Settings(仿 tests/test_config.py 的 _base_kwargs):_env_file=None 屏蔽 .env。
    embed_api_key 必须非空——langchain-openai 1.6 对空 key 在构造时就抛 OpenAIError。"""
    kwargs = {
        "_env_file": None,
        "llm_base_url": "https://x",
        "llm_api_key": "k",
        "llm_model": "m",
        "embed_api_key": "sk-test",
    }
    kwargs.update(over)
    return kwargs


def test_get_embedder_points_to_siliconflow():
    emb = get_embedder(Settings(**_settings_kwargs()))
    assert emb.model == "BAAI/bge-m3"                  # 默认模型
    assert emb.openai_api_base == "https://api.siliconflow.cn/v1"  # base_url 断言:参数搞丢时流量会静默改道 api.openai.com
    assert emb.check_embedding_ctx_length is False     # 第三方兼容端点跳过 tiktoken 切分


def test_get_embedder_cached_per_key(monkeypatch):
    """挂账 #1:唯一构造处按 (base_url, api_key, model) 进程级缓存;同参数两次调用同一实例。

    构造计数用替身(不出网不建真 client),缓存字典换新以隔离同进程其它用例的残留。
    """
    import app.knowledge.embeddings as mod

    created = []

    class CountingEmbeddings:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr(mod, "OpenAIEmbeddings", CountingEmbeddings)
    monkeypatch.setattr(mod, "_EMBED_CACHE", {})

    s1 = Settings(**_settings_kwargs())
    assert mod.get_embedder(s1) is mod.get_embedder(s1)  # 同参数两次 → 同一实例
    assert len(created) == 1                             # 只构造一次
    assert created[0]["model"] == "BAAI/bge-m3"                     # 构造参数逐项钉,防缓存键与传参脱节
    assert created[0]["base_url"] == "https://api.siliconflow.cn/v1"

    s2 = Settings(**_settings_kwargs(embed_api_key="sk-other"))
    assert mod.get_embedder(s2) is not mod.get_embedder(s1)
    assert len(created) == 2                             # key 变 → 各建

    s3 = Settings(**_settings_kwargs(embed_model="BAAI/other-embed"))
    assert mod.get_embedder(s3) is not mod.get_embedder(s1)
    assert len(created) == 3                             # model 变 → 各建

    s4 = Settings(**_settings_kwargs(embed_base_url="https://other.example/v1"))
    assert mod.get_embedder(s4) is not mod.get_embedder(s1)
    assert len(created) == 4                             # base_url 变 → 各建(键三元组第三元)


class FakeEmbedder:
    def __init__(self, vectors):
        self._vectors = vectors

    async def aembed_documents(self, texts):
        return self._vectors


async def test_embed_texts_passes_valid():
    vecs = await embed_texts(FakeEmbedder([[0.1] * 1024, [0.2] * 1024]), ["a", "b"], dim=1024)
    assert len(vecs) == 2 and len(vecs[0]) == 1024


async def test_embed_texts_rejects_wrong_dim():
    with pytest.raises(EmbeddingInvalidError):
        await embed_texts(FakeEmbedder([[0.1] * 512]), ["a"], dim=1024)


async def test_embed_texts_rejects_empty_vector():
    with pytest.raises(EmbeddingInvalidError):
        await embed_texts(FakeEmbedder([[]]), ["a"], dim=1024)


async def test_embed_texts_rejects_count_mismatch():
    with pytest.raises(EmbeddingInvalidError):
        await embed_texts(FakeEmbedder([[0.1] * 1024]), ["a", "b"], dim=1024)


async def test_embed_query_single():
    vec = await embed_query(FakeEmbedder([[0.3] * 1024]), "邮费是多少", dim=1024)
    assert len(vec) == 1024
