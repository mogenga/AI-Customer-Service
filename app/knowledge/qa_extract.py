# app/knowledge/qa_extract.py
"""LLM 抽取问答对:拼 prompt → 调模型 → 解析 JSON(解析为纯函数可单测)。"""
import json
import re
from typing import TYPE_CHECKING

from app.prompts.qa_mining import QA_MINING_PROMPT

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

__all__ = ["extract_qa_pairs", "parse_qa_pairs"]

_DECODER = json.JSONDecoder()


def _scan_first_array(text: str) -> list | None:
    """从每个 ``[`` 位置逐个尝试 raw_decode,返回第一个成功且为数组的结果;无则 None。

    天然容忍前缀散文(散文里的非 JSON 方括号解析失败自动跳过)、后缀垃圾与多数组(取第一个)。
    """
    idx = text.find("[")
    while idx != -1:
        try:
            data, _ = _DECODER.raw_decode(text[idx:])
        except json.JSONDecodeError:
            idx = text.find("[", idx + 1)
            continue
        if isinstance(data, list):
            return data
        idx = text.find("[", idx + 1)
    return None


def parse_qa_pairs(text: str) -> list[dict]:
    """容忍 ```json 围栏与前后噪音;丢非法条目(空问法/缺答案/非字典/null/数值字段)。"""
    fenced = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    data = None
    if fenced is not None:
        try:
            data = json.loads(fenced.group(1))
        except json.JSONDecodeError:
            data = None  # 围栏内容残缺 → 回落全文扫描
    if data is None:
        data = _scan_first_array(text)
    if not isinstance(data, list):
        return []
    return [
        {"question": item["question"].strip(), "answer": item["answer"].strip()}
        for item in data
        if isinstance(item, dict)
        and isinstance(item.get("question"), str) and item["question"].strip()
        and isinstance(item.get("answer"), str) and item["answer"].strip()
    ]


async def extract_qa_pairs(llm: "BaseChatModel", transcripts: str) -> list[dict]:
    response = await llm.ainvoke(QA_MINING_PROMPT.format(transcripts=transcripts))
    return parse_qa_pairs(response.text)
