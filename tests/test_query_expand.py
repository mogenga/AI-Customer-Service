# tests/test_query_expand.py
"""Query 扩写解析与降级:正常 JSON/代码围栏/散文前缀/坏契约/LLM 抛异常 → 都不挡多路检索。

扩写是增益不是闸门:任何失败一律降级为 [question](逐字,不 strip/清洗);
成功则只收非空字符串、按原序去重、截断到 max_queries。
max_queries < 1 视为无效上限:截断到 0 条毫无用处,实现直接返回 [question] 且不外呼
(见 app/knowledge/query_expand.py 的 docstring)。
"""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda

from app.graph.prompts import QUERY_EXPAND_SYSTEM_PROMPT
from app.knowledge.query_expand import expand_query

QUESTION = "收到的耳机被压坏了,能退吗"
ORDER_SUMMARY = ("订单号:1002;状态:已签收;商品:真无线降噪耳机;"
                 "金额:¥699.00;签收日期:2026-10-11")


class FakeLLM:
    """最小 fake:ainvoke 返回预设文本(或抛预设异常),记录收到的消息钉接线(test_query_rewrite 同款形态)。"""

    def __init__(self, text=None, exc=None):
        self._text = text
        self._exc = exc
        self.seen = []

    async def ainvoke(self, messages):
        self.seen.append(list(messages))
        if self._exc is not None:
            raise self._exc
        return AIMessage(content=self._text or "")


@pytest.fixture
def fake_llm():
    """工厂 fixture:各用例按需注入 canned 文本/异常。"""
    def _make(text=None, exc=None):
        return FakeLLM(text=text, exc=exc)
    return _make


async def test_expand_returns_queries_and_wires_prompt(fake_llm):
    queries = ["耳机破损退款条件", "耳机破损退款流程", "退款到账时效"]
    llm = fake_llm(text=json.dumps({"queries": queries}, ensure_ascii=False))
    out = await expand_query(llm, QUESTION, order_summary=ORDER_SUMMARY)
    assert out == queries
    # 接线:恰好一次调用;System 是扩写 prompt,Human 同时带用户问题与订单摘要
    assert len(llm.seen) == 1
    system, human = llm.seen[0]
    assert isinstance(system, SystemMessage)
    assert system.content == QUERY_EXPAND_SYSTEM_PROMPT
    assert isinstance(human, HumanMessage)
    assert QUESTION in human.content
    assert ORDER_SUMMARY in human.content


async def test_expand_omits_empty_order_summary(fake_llm):
    # 无订单摘要(空串/纯空白)时不渲染摘要段,问题照常进 Human
    for summary in ("", "   "):
        llm = fake_llm(text=json.dumps({"queries": ["退货条件", "退款流程"]},
                                       ensure_ascii=False))
        out = await expand_query(llm, QUESTION, order_summary=summary)
        assert out == ["退货条件", "退款流程"]
        human = llm.seen[0][1]
        assert human.content.count(QUESTION) == 1
        assert "订单摘要" not in human.content


async def test_expand_parses_fenced_json_with_prose(fake_llm):
    text = ('扩写如下:\n```json\n'
            '{"queries": ["七天无理由条件", "退货运费谁承担"]}\n'
            '```\n以上。')
    out = await expand_query(fake_llm(text=text), QUESTION)
    assert out == ["七天无理由条件", "退货运费谁承担"]


async def test_expand_parses_bare_json_with_prose_prefix(fake_llm):
    text = '好的,结果:{"queries": ["破损退款条件", "赔偿流程"]} 完毕'
    out = await expand_query(fake_llm(text=text), QUESTION)
    assert out == ["破损退款条件", "赔偿流程"]


async def test_expand_dedupes_and_strips_preserving_order(fake_llm):
    # 条目先 strip 再按原序去重:空白变体算同一条,保留首次出现的位置
    raw = ["退货条件", " 退货条件 ", "退款流程", "退货条件", "运费谁承担"]
    llm = fake_llm(text=json.dumps({"queries": raw}, ensure_ascii=False))
    out = await expand_query(llm, QUESTION)
    assert out == ["退货条件", "退款流程", "运费谁承担"]


async def test_expand_truncates_after_dedupe(fake_llm):
    # 先去重再截断:["A","A","B","C"] 上限 2 → ["A","B"](先截断会只剩 ["A"])
    llm = fake_llm(text=json.dumps({"queries": ["A", "A", "B", "C"]}, ensure_ascii=False))
    out = await expand_query(llm, QUESTION, max_queries=2)
    assert out == ["A", "B"]


async def test_expand_truncates_to_max_queries(fake_llm):
    queries = [f"查询{i}" for i in range(1, 7)]
    llm = fake_llm(text=json.dumps({"queries": queries}, ensure_ascii=False))
    assert await expand_query(llm, QUESTION, max_queries=4) == queries[:4]
    assert await expand_query(llm, QUESTION, max_queries=1) == queries[:1]


async def test_expand_drops_non_string_entries(fake_llm):
    # dict/数字/布尔/None 剔除,不字符串化混入(不得产出 "{'a': 1}"/"5")
    raw = [{"a": 1}, 5, True, None, "真查询"]
    llm = fake_llm(text=json.dumps({"queries": raw}, ensure_ascii=False))
    out = await expand_query(llm, QUESTION)
    assert out == ["真查询"]


@pytest.mark.parametrize("text", [
    '{"queries": "七天无理由"}',            # 字符串不是数组 → 不按字符迭代
    '{"queries": {"a": 1}}',                # dict → 降级
    '{"queries": []}',                      # 空数组 → 降级
    '{"queries": ["", "   ", 5, None]}',    # 过滤后为空 → 降级
    '{"other": ["不是查询"]}',              # 缺 queries 键 → 降级
    '模型抽风输出,没有任何 JSON',            # 非法 JSON → 降级
    '["queries", "数组顶层"]',               # 顶层是数组 → 降级
])
async def test_expand_falls_back_to_question(fake_llm, text):
    # 失败降级必须逐字回原话(尾随空格不得 strip)
    question = "东西坏了咋整 "
    out = await expand_query(fake_llm(text=text), question)
    assert out == [question]
    assert out[0] == question


async def test_expand_falls_back_on_llm_error(fake_llm):
    question = "东西坏了咋整 "
    out = await expand_query(fake_llm(exc=RuntimeError("upstream down")), question,
                             order_summary=ORDER_SUMMARY)
    assert out == [question]
    assert out[0] == question


async def test_expand_accepts_runnable_fake_returning_plain_string():
    # 图任务注入的 fake 常是直接返回 JSON 字符串的 RunnableLambda(test_graph_preprocess 先例);
    # 不能静默降级成单查询
    fake = RunnableLambda(lambda _: '{"queries": ["退货条件", "退款流程"]}')
    out = await expand_query(fake, QUESTION)
    assert out == ["退货条件", "退款流程"]


async def test_expand_returns_question_when_answer_has_no_json():
    fake = RunnableLambda(lambda _: "抱歉,我无法扩写")
    out = await expand_query(fake, QUESTION)
    assert out == [QUESTION]


@pytest.mark.parametrize("max_queries", [0, -1, -5])
async def test_expand_non_positive_max_queries_returns_question_without_calling_llm(
        fake_llm, max_queries):
    # 截断到 0 条毫无用处:防御性直接回 [question],且不外呼浪费一次模型调用
    llm = fake_llm(text=json.dumps({"queries": ["查询1", "查询2"]}, ensure_ascii=False))
    out = await expand_query(llm, QUESTION, max_queries=max_queries)
    assert out == [QUESTION]
    assert llm.seen == []
