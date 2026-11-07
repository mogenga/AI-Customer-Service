# tests/test_query_rewrite.py
"""改写 JSON 解析与降级:合法 JSON/带代码围栏/非法输出/LLM 抛异常 → 都不挡检索。

改写是增益不是闸门:任何解析失败/上游异常一律降级为 (原话, []),绝不抛出;
降级断言逐字比对原话(normalized == query,不得 strip/清洗)。
"""
import asyncio
import json
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.knowledge.query_rewrite import RewriteResult, rewrite_query
from app.prompts.query_rewrite import QUERY_REWRITE_SYSTEM_PROMPT

QUERY = "买贵了能退差价不"


class FakeLLM:
    """最小 fake:ainvoke 返回预设文本(或抛预设异常),记录收到的消息钉接线(test_mine_qa 同款形态)。"""

    def __init__(self, text=None, exc=None):
        self._text = text
        self._exc = exc
        self.seen = []

    async def ainvoke(self, messages):
        self.seen.append(list(messages))
        if self._exc is not None:
            raise self._exc
        return AIMessage(content=self._text or "")


class SlowLLM:
    """慢 fake:ainvoke 先睡 1s 再返回——超时必须由 rewrite_query 自己兜住,不靠外层取消。"""

    def __init__(self, text=None):
        self._text = text

    async def ainvoke(self, messages):
        await asyncio.sleep(1)
        return AIMessage(content=self._text or "")


@pytest.fixture
def fake_llm():
    """工厂 fixture:各用例按需注入 canned 文本/异常(计划骨架的 fake_llm 入参形态)。"""
    def _make(text=None, exc=None):
        return FakeLLM(text=text, exc=exc)
    return _make


async def test_parse_normal_json(fake_llm):
    llm = fake_llm(text=json.dumps(
        {"normalized": "价格保护怎么申请", "synonyms": ["买完降价了能补差价吗", "价保怎么弄"]},
        ensure_ascii=False))
    out = await rewrite_query(llm, QUERY)
    assert out == RewriteResult(normalized="价格保护怎么申请",
                                synonyms=["买完降价了能补差价吗", "价保怎么弄"])
    # 接线:恰好一次调用,System prompt 在前、用户原话在后
    assert len(llm.seen) == 1
    assert isinstance(llm.seen[0][0], SystemMessage)
    assert llm.seen[0][0].content == QUERY_REWRITE_SYSTEM_PROMPT
    assert isinstance(llm.seen[0][1], HumanMessage)
    assert llm.seen[0][1].content == QUERY


async def test_parse_json_in_code_fence(fake_llm):
    text = ('改写如下:\n```json\n'
            '{"normalized": "退货政策是什么", "synonyms": ["退货流程怎么走"]}\n'
            '```\n以上。')
    out = await rewrite_query(fake_llm(text=text), QUERY)
    assert out == RewriteResult(normalized="退货政策是什么", synonyms=["退货流程怎么走"])


async def test_parse_bare_json_with_prose_prefix(fake_llm):
    # 围栏外散文夹裸 JSON(qa_extract 容错先例):全文扫描取第一个完整对象
    text = '好的,改写结果:{"normalized": "退货政策是什么", "synonyms": []} 完毕'
    out = await rewrite_query(fake_llm(text=text), QUERY)
    assert out == RewriteResult(normalized="退货政策是什么", synonyms=[])


async def test_fallback_on_garbage(fake_llm):
    query = "东西坏了咋整 "  # 尾随空格:降级必须逐字回原话(不得 strip)
    out = await rewrite_query(fake_llm(text="模型抽风输出,没有任何 JSON"), query)
    assert out == RewriteResult(normalized=query, synonyms=[])
    assert out.normalized == query  # 逐字


async def test_fallback_on_llm_error(fake_llm):
    out = await rewrite_query(fake_llm(exc=RuntimeError("upstream down")), QUERY)
    assert out == RewriteResult(normalized=QUERY, synonyms=[])
    assert out.normalized == QUERY  # 逐字


async def test_rewrite_timeout_degrades_to_original():
    """改写 LLM 挂住 → 自己的 wait_for 到点 TimeoutError → 既有 except 降级 (原话, []),
    绝不把取消抛给调用方(外层 20s 工具预算不能被改写吃光)。"""
    started = time.monotonic()
    out = await rewrite_query(SlowLLM(), "原话", timeout=0.05)
    elapsed = time.monotonic() - started
    assert out == RewriteResult(normalized="原话", synonyms=[])
    assert elapsed < 0.5


async def test_rewrite_without_timeout_still_works(fake_llm):
    """timeout 显式 None = 缺省行为:不加 wait_for,正常解析出参不变。"""
    llm = fake_llm(text=json.dumps({"normalized": "标准问法", "synonyms": ["同义"]},
                                   ensure_ascii=False))
    out = await rewrite_query(llm, QUERY, timeout=None)
    assert out == RewriteResult(normalized="标准问法", synonyms=["同义"])
    assert len(llm.seen) == 1


async def test_synonyms_capped(fake_llm):
    raw = ["a1", "a2", "a3", "a4", "a5", "a6", "a7", "", "   "]
    text = json.dumps({"normalized": "标准问法", "synonyms": raw}, ensure_ascii=False)
    out = await rewrite_query(fake_llm(text=text), QUERY)
    assert out.synonyms == ["a1", "a2", "a3", "a4", "a5"]  # 先滤空串再截 ≤5
    assert out.normalized == "标准问法"


async def test_normalized_empty_falls_back_to_query(fake_llm):
    text = json.dumps({"normalized": "", "synonyms": ["退货流程"]}, ensure_ascii=False)
    out = await rewrite_query(fake_llm(text=text), QUERY)
    assert out == RewriteResult(normalized=QUERY, synonyms=["退货流程"])


async def test_normalized_whitespace_falls_back_to_query(fake_llm):
    text = json.dumps({"normalized": "  \n ", "synonyms": []}, ensure_ascii=False)
    out = await rewrite_query(fake_llm(text=text), QUERY)
    assert out == RewriteResult(normalized=QUERY, synonyms=[])


async def test_synonyms_not_list_degrades_to_empty(fake_llm):
    # synonyms 是字符串不是数组 → 降级为 [](不得按字符迭代炸出 ["价","保"])
    text = json.dumps({"normalized": "标准问法", "synonyms": "价保"}, ensure_ascii=False)
    out = await rewrite_query(fake_llm(text=text), QUERY)
    assert out == RewriteResult(normalized="标准问法", synonyms=[])


async def test_normalized_non_string_falls_back_to_query(fake_llm):
    # normalized 是 dict 等非字符串值 → str() 收敛不得混入,回退原话(qa_extract 严格先例)
    text = json.dumps({"normalized": {"a": 1}, "synonyms": []}, ensure_ascii=False)
    out = await rewrite_query(fake_llm(text=text), QUERY)
    assert out == RewriteResult(normalized=QUERY, synonyms=[])


async def test_synonyms_non_string_entries_dropped(fake_llm):
    # dict/数字条目剔除而非字符串化混入(不得产出 "{'a': 1}"/"5" 当检索词)
    text = json.dumps(
        {"normalized": "标准问法", "synonyms": [{"a": 1}, 5, "真同义"]}, ensure_ascii=False)
    out = await rewrite_query(fake_llm(text=text), QUERY)
    assert out == RewriteResult(normalized="标准问法", synonyms=["真同义"])


async def test_data_not_dict_degrades(fake_llm):
    # 顶层是 JSON 数组(非 dict)→ 整体降级为 (原话, [])
    text = json.dumps(["normalized", "synonyms"], ensure_ascii=False)
    out = await rewrite_query(fake_llm(text=text), QUERY)
    assert out == RewriteResult(normalized=QUERY, synonyms=[])
