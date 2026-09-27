# app/knowledge/qa_extract.py
"""LLM 抽取问答对:拼 prompt → 调模型 → 解析 JSON(解析为纯函数可单测)。"""
import json
import re

from app.prompts.qa_mining import QA_MINING_PROMPT

__all__ = ["extract_qa_pairs", "parse_qa_pairs"]


def parse_qa_pairs(text: str) -> list[dict]:
    """容忍 ```json 围栏与前后噪音;丢非法条目(空问法/缺答案/非字典)。"""
    fenced = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    raw = fenced.group(1) if fenced else text[text.find("[") : text.rfind("]") + 1]
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return [
        {"question": str(item["question"]).strip(), "answer": str(item["answer"]).strip()}
        for item in data
        if isinstance(item, dict)
        and str(item.get("question", "")).strip()
        and str(item.get("answer", "")).strip()
    ]


async def extract_qa_pairs(llm, transcripts: str) -> list[dict]:
    response = await llm.ainvoke(QA_MINING_PROMPT.format(transcripts=transcripts))
    return parse_qa_pairs(response.text if hasattr(response, "text") else str(response.content))
