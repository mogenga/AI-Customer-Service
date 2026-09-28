# tests/test_tools_knowledge.py
"""query_faq 重写:契约不变(入参/出参 shape),向量检索内部,fake 注入不出网。

注入面(与 Step 3 实现对齐):make_query_faq(session_factory, settings, *, embedder=..., store=...);
MySQL 回查通过 monkeypatch app.tools.knowledge.KnowledgeChunkRepo 顶替,不起真连接。
"""
import json

import app.tools.knowledge as knowledge_mod
from app.core.config import Settings
from app.tools.knowledge import make_query_faq


def _stub_settings(**over):
    kwargs = {"_env_file": None, "llm_base_url": "https://x", "llm_api_key": "k", "llm_model": "m",
              "embed_api_key": "sk-test", "embed_dim": 8, "faq_top_k": 3}
    kwargs.update(over)
    return Settings(**kwargs)


class FakeEmbedder:
    async def aembed_documents(self, texts):
        return [[0.5] * 8 for _ in texts]


class FakeStore:
    def __init__(self, ids):
        self._ids = ids

    async def search_ids(self, vector, top_k):
        return self._ids[:top_k]


class FakeSessionFactory:
    def __call__(self):
        return self          # 工具体走 `async with session_factory() as ...`,工厂必须可调用

    async def __aenter__(self):
        return object()      # session 占位:Repo 已被 monkeypatch,不真正用

    async def __aexit__(self, *exc):
        return False


class FakeRepoRow:
    def __init__(self, id, question, answer, category):
        self.id, self.questions, self.answer, self.category = id, question, answer, category


def _patch_repo(monkeypatch, rows_by_id):
    class FakeRepo:
        def __init__(self, session):
            pass

        async def get_by_ids(self, ids):
            return [rows_by_id[i] for i in ids if i in rows_by_id]   # 按 given 序,缺行滤掉

    monkeypatch.setattr(knowledge_mod, "KnowledgeChunkRepo", FakeRepo)


async def test_contract_shape_preserved(monkeypatch):
    rows = {
        7: FakeRepoRow(7, "邮费是多少?\n七天无理由退货要满足什么条件?", "满99包邮。", "商品FAQ > 退换货"),
        3: FakeRepoRow(3, "怎么开发票?", "备注抬头。", "商品FAQ > 退换货"),
    }
    _patch_repo(monkeypatch, rows)
    tool = make_query_faq(
        FakeSessionFactory(), _stub_settings(),
        embedder=FakeEmbedder(), store=FakeStore([7, 3, 999]),   # 999 不在 MySQL:应滤掉
    )
    out = json.loads(await tool.ainvoke({"keyword": "邮费多少钱"}))
    assert set(out) == {"results"}                               # 出参 shape 不变
    assert [r["question"] for r in out["results"]] == ["邮费是多少?\n七天无理由退货要满足什么条件?", "怎么开发票?"]
    assert set(out["results"][0]) == {"question", "answer", "category"}
    assert out["results"][0]["category"] == "商品FAQ > 退换货"


async def test_zero_hit_returns_hint(monkeypatch):
    _patch_repo(monkeypatch, {})
    tool = make_query_faq(FakeSessionFactory(), _stub_settings(), embedder=FakeEmbedder(), store=FakeStore([]))
    out = json.loads(await tool.ainvoke({"keyword": "外星商品怎么退"}))
    assert out == {"results": [], "hint": "未命中,请按平台一般规则回答并说明仅供参考"}
