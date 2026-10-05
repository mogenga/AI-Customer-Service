# tests/test_rag_eval_generation.py
"""评估生成段回归钉:上线管线(b 段)证据解包 + 失败兜底答案的拒答形态。

T16 真跑抓到的 AttributeError:'list' object has no attribute 'get'——_hybrid_rerank 返回
(items, blobs) 二元组,b 段没解包就把整只元组当证据列表传进 _generate_answer →
_evidence_block 首元素是 list 不是 dict。本文件用 fake 检索件 + fake LLM 钉死解包契约:
真跑冒烟证明不了的形态回归,这里必须红。
"""
from langchain_core.messages import AIMessage

import evals.run_rag_eval as rag_eval
from app.core.config import Settings

# query_faq v2 形态的单条证据(_evidence_block 只吃 n/section_path/question/answer)
_ITEM = {"n": 1, "chunk_id": 101, "section_path": "售后政策 > 退换货",
         "question": "七天无理由退货要满足什么条件", "answer": "七天可退",
         "category": "售后政策", "score": 0.9}
_BLOB = "售后政策 售后政策 > 退换货 七天无理由退货要满足什么条件"

_CASES = [
    {"id": "A01", "bucket": "A_policy", "query": "七天无理由退货要满足什么条件",
     "signals": ["无理由退货"], "expect_refusal": False},
    {"id": "D01", "bucket": "D_oob", "query": "你们在哪些城市有线下门店",
     "signals": [], "expect_refusal": True},
]
_ANSWERABLE = [_CASES[0]]
_OOB = [_CASES[1]]

_EVIDENCE = {s: {"A01": [_ITEM]} for s in rag_eval.STRATEGIES}


def _settings() -> Settings:
    return Settings(_env_file=None, llm_base_url="https://t", llm_api_key="sk-test",
                    llm_model="fake-model")


class _FakeLLM:
    """生成侧 fake:ainvoke 返回固定文本(实质回答,非拒答形态)。"""

    async def ainvoke(self, messages):
        return AIMessage(content="七天无理由退货,商品不影响二次销售即可 [1]")


async def test_online_pipeline_unpacks_hybrid_rerank_tuple(monkeypatch):
    """b 段:_hybrid_rerank 的 (items, blobs) 二元组必须解包后才喂生成/裁判。

    突变自查:b 段改回 `items = await _hybrid_rerank(...)`(整只元组直传)→ 本用例红
    (AttributeError: 'list' object has no attribute 'get')。
    """

    async def fake_hybrid_rerank(query_dense, query_bm25, **kwargs):
        assert query_dense == "归一化问法"          # dense 路喂 normalized(T9 词面分工)
        assert "同义词" in query_bm25               # BM25 路+重排喂 normalized+synonyms
        return [_ITEM], [_BLOB]

    async def fake_rewrite(llm, query):
        from app.knowledge.query_rewrite import RewriteResult
        return RewriteResult("归一化问法", ["同义词"])

    async def fake_judge(judge_llm, query, evidences, answer):
        assert isinstance(evidences, list) and evidences == [_ITEM]   # 裁判收的是证据列表本体
        return {"verdict": "faithful", "reason": "有出处"}

    monkeypatch.setattr(rag_eval, "rewrite_query", fake_rewrite)
    monkeypatch.setattr(rag_eval, "_hybrid_rerank", fake_hybrid_rerank)
    monkeypatch.setattr(rag_eval, "judge_answer", fake_judge)

    generation, online_coverage = await rag_eval.run_generation_section(
        _CASES, _ANSWERABLE, _OOB, rewriter=_FakeLLM(), judge=None,
        judge_model_name="fake-model", evidence=_EVIDENCE, store=None, reranker=None,
        embedder=None, session_factory=None, settings=_settings())

    # 生成/裁判全程吃 list 形态证据:非拒答 → 覆盖度满格;faithful → 桶计数 1/1
    assert generation["answer_coverage"] == {s: 1.0 for s in rag_eval.STRATEGIES}
    assert generation["faithfulness"]["A_policy"] == {"faithful": 1, "total": 1}
    assert sum(b["total"] for b in generation["faithfulness"].values()) == 1
    assert generation["oob_refusal_rate"] == 0.0
    assert generation["faithfulness_cases"] == []
    assert online_coverage == 1.0


def test_generation_failure_answer_is_refusal_form():
    """单题生成失败的兜底答案必须被 is_refusal 认成拒答(计拒答,不炸的计数口径)。"""
    from evals.rag_metrics import is_refusal
    assert is_refusal(rag_eval._GENERATION_FAILURE_ANSWER)
