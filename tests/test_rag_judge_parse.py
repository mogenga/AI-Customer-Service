# tests/test_rag_judge_parse.py
"""裁判输出解析:{verdict, reason};容忍代码围栏;verdict 只认 faithful/hallucination。

全部纯 fake(零外呼);解析失败/verdict 非法/LLM 异常原样上抛(半份语义由 T16 兜),
reason 缺失或非字符串收敛 ""(不炸)。消息组装按【用户问题】【证据列表】【待判答案】三段钉死。
"""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.prompts.rag_judge import FAITHFULNESS_JUDGE_SYSTEM_PROMPT
from evals.rag_judge_client import judge_answer

QUERY = "退货运费谁出"
# query_faq v2 出参形态:{n, chunk_id, section_path, question, answer, category, score}
EVIDENCES = [{"n": 1, "chunk_id": 101, "section_path": "售后政策 > 退换货",
              "question": "七天无理由退货的运费由谁承担", "answer": "非质量问题退货,邮寄运费由买家承担",
              "category": "售后政策", "score": 0.87}]
ANSWER = "运费由买家承担"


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


async def test_parse_verdict_and_reason():
    llm = FakeLLM(text=json.dumps({"verdict": "hallucination", "reason": "平台承担与 3 个工作日无证据出处"},
                                  ensure_ascii=False))
    out = await judge_answer(llm, QUERY, EVIDENCES, ANSWER)
    assert out == {"verdict": "hallucination", "reason": "平台承担与 3 个工作日无证据出处"}
    # 接线:恰好一次调用,System prompt 在前;Human 按【问题】【证据】【答案】三段组装
    assert len(llm.seen) == 1
    assert isinstance(llm.seen[0][0], SystemMessage)
    assert llm.seen[0][0].content == FAITHFULNESS_JUDGE_SYSTEM_PROMPT
    human = llm.seen[0][1]
    assert isinstance(human, HumanMessage)
    assert "【用户问题】\n退货运费谁出" in human.content
    assert ("[1] (售后政策 > 退换货) 问题:七天无理由退货的运费由谁承担 "
            "答:非质量问题退货,邮寄运费由买家承担") in human.content
    assert "【待判答案】\n运费由买家承担" in human.content


def test_prompt_keys_never_drift():
    # prompt 的 JSON 键名与两个枚举值与解析侧取值永不漂移(test_prompts 改写 prompt 同款守卫)
    for key in ("verdict", "faithful", "hallucination", "reason", "JSON"):
        assert key in FAITHFULNESS_JUDGE_SYSTEM_PROMPT


async def test_parse_code_fence():
    text = ('判定如下:\n```json\n{"verdict": "faithful", "reason": "运费承担与证据一致"}\n```\n以上。')
    out = await judge_answer(FakeLLM(text=text), QUERY, EVIDENCES, ANSWER)
    assert out == {"verdict": "faithful", "reason": "运费承担与证据一致"}


async def test_parse_json_in_prose():
    # 散文夹裸 JSON:全文扫描取第一个完整对象(qa_extract 容错先例)
    text = '好的,判定:{"verdict": "hallucination", "reason": "到账时限无出处"} 完毕'
    out = await judge_answer(FakeLLM(text=text), QUERY, EVIDENCES, ANSWER)
    assert out == {"verdict": "hallucination", "reason": "到账时限无出处"}


async def test_invalid_verdict_raises():
    # "uncertain" 等第三态一律 ValueError(与解析失败同途;不许静默放行)
    text = json.dumps({"verdict": "uncertain", "reason": "拿不准"}, ensure_ascii=False)
    with pytest.raises(ValueError, match="verdict"):
        await judge_answer(FakeLLM(text=text), QUERY, EVIDENCES, ANSWER)


async def test_missing_reason_defaults_empty():
    text = json.dumps({"verdict": "faithful"}, ensure_ascii=False)
    out = await judge_answer(FakeLLM(text=text), QUERY, EVIDENCES, ANSWER)
    assert out == {"verdict": "faithful", "reason": ""}


async def test_non_string_reason_defaults_empty():
    # reason 是 dict/数值等非字符串 → 收敛 "",不得 str() 收敛混入 "{'a': 1}"(qa_extract 严格先例)
    text = json.dumps({"verdict": "faithful", "reason": {"why": 1}}, ensure_ascii=False)
    out = await judge_answer(FakeLLM(text=text), QUERY, EVIDENCES, ANSWER)
    assert out == {"verdict": "faithful", "reason": ""}


async def test_garbage_raises():
    with pytest.raises(ValueError):
        await judge_answer(FakeLLM(text="模型抽风输出,没有任何 JSON"), QUERY, EVIDENCES, ANSWER)


async def test_non_dict_raises():
    # 顶层 JSON 数组/纯数值(非对象)→ ValueError
    with pytest.raises(ValueError):
        await judge_answer(FakeLLM(text="[1, 2, 3]"), QUERY, EVIDENCES, ANSWER)
    with pytest.raises(ValueError):
        await judge_answer(FakeLLM(text="42"), QUERY, EVIDENCES, ANSWER)


async def test_llm_error_propagates():
    # LLM 异常原样上抛,不吞不降级(judge_answer 无降级契约,半份语义由 T16 兜)
    llm = FakeLLM(exc=RuntimeError("upstream down"))
    with pytest.raises(RuntimeError, match="upstream down"):
        await judge_answer(llm, QUERY, EVIDENCES, ANSWER)


async def test_evidence_number_follows_n_not_position():
    # query_faq v2 出参数组按首尾放置序排列,位置 ≠ n:编号必须用条目自带的 n,
    # 行序保持入参序——否则裁判拿答案引用的 [n] 对照错行,verdict/KPI/citations 静默污染(spec §6)
    evidences = [
        {"n": 3, "chunk_id": 103, "section_path": "售后政策 > 发票", "question": "发票抬头能改吗",
         "answer": "A3", "category": "售后政策", "score": 0.6},
        {"n": 1, "chunk_id": 101, "section_path": "售后政策 > 退换货", "question": "七天无理由退货",
         "answer": "A1", "category": "售后政策", "score": 0.9},
        {"n": 2, "chunk_id": 102, "section_path": "售后政策 > 邮费", "question": "满99包邮",
         "answer": "A2", "category": "售后政策", "score": 0.8},
    ]
    llm = FakeLLM(text=json.dumps({"verdict": "faithful", "reason": "一致"}, ensure_ascii=False))
    await judge_answer(llm, QUERY, evidences, ANSWER)
    block = llm.seen[0][1].content.split("【证据列表】\n")[1].split("\n\n")[0]
    assert block.splitlines() == [
        "[3] (售后政策 > 发票) 问题:发票抬头能改吗 答:A3",
        "[1] (售后政策 > 退换货) 问题:七天无理由退货 答:A1",
        "[2] (售后政策 > 邮费) 问题:满99包邮 答:A2",
    ]


async def test_missing_n_falls_back_to_position():
    # 无 n 的裸列表(防御路径)回落位置序号,不炸
    evidences = [{"question": "Q", "answer": "A", "section_path": "路"}]
    llm = FakeLLM(text=json.dumps({"verdict": "faithful", "reason": ""}, ensure_ascii=False))
    await judge_answer(llm, QUERY, evidences, ANSWER)
    assert "[1] (路) 问题:Q 答:A" in llm.seen[0][1].content


async def test_missing_verdict_key_raises():
    # verdict 键整体缺失(只有 reason)→ 取 None 走白名单路径 ValueError
    text = json.dumps({"reason": "只有理由"}, ensure_ascii=False)
    with pytest.raises(ValueError, match="verdict"):
        await judge_answer(FakeLLM(text=text), QUERY, EVIDENCES, ANSWER)
