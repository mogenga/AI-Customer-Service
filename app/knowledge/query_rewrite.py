# app/knowledge/query_rewrite.py
"""Query 理解(ch04):口语归一 + 同义词扩展,只作用于检索侧,不落库不拆存。

改写是增益不是闸门:解析失败/上游异常一律降级为 (原话, []),绝不挡检索。
"""
import asyncio
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from langchain_core.messages import HumanMessage, SystemMessage

from app.prompts.query_rewrite import QUERY_REWRITE_SYSTEM_PROMPT

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

__all__ = ["RewriteResult", "parse_json_object", "rewrite_query"]

_DECODER = json.JSONDecoder()
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _scan_first_object(text: str) -> dict | None:
    """从每个 ``{`` 位置逐个尝试 raw_decode,返回第一个成功且为 dict 的结果;无则 None。

    与 qa_extract._scan_first_array 同形态:天然容忍前缀散文(散文里的非 JSON 花括号
    解析失败自动跳过)、后缀垃圾与多对象(取第一个)。
    """
    idx = text.find("{")
    while idx != -1:
        try:
            data, _ = _DECODER.raw_decode(text[idx:])
        except json.JSONDecodeError:
            idx = text.find("{", idx + 1)
            continue
        if isinstance(data, dict):
            return data
        idx = text.find("{", idx + 1)
    return None


def parse_json_object(text: str) -> dict:
    """容忍 ```json 围栏与前后散文;取首个完整 JSON 对象。非 dict/解析失败抛 ValueError。

    公开导出(eval 域同构复用):evals/rag_judge_client.py 的裁判输出解析 import 本函数,
    不在 evals 侧复制第二份扫描器。解析形态沿用 qa_extract.parse_qa_pairs 先例(围栏命中
    优先、残缺回落全文扫描);对象版按其形态新写——qa_extract 面向 [...] 数组,此处面向
    {...} 对象,不共用扫描器。
    """
    fenced = _FENCE_RE.search(text)
    if fenced is not None:
        try:
            data = json.loads(fenced.group(1))
        except json.JSONDecodeError:
            data = None  # 围栏内容残缺 → 回落全文扫描
        if isinstance(data, dict):
            return data
    data = _scan_first_object(text)
    if isinstance(data, dict):
        return data
    raise ValueError("改写输出中未找到 JSON 对象")


@dataclass
class RewriteResult:
    normalized: str
    synonyms: list[str]


async def rewrite_query(llm: "BaseChatModel", query: str, *,
                        timeout: float | None = None) -> RewriteResult:
    """改写成功 → (normalized, ≤5 个同义词);任何失败 → (query 原话, [])。绝不向上抛。

    timeout 非 None 时给单次 LLM 外呼加 asyncio.wait_for:到点 asyncio.TimeoutError 由既有
    except Exception 走降级,绝不挡检索(外层工具预算不能被改写吃光)。
    """
    try:
        messages = [SystemMessage(content=QUERY_REWRITE_SYSTEM_PROMPT),
                    HumanMessage(content=query)]
        if timeout is not None:
            msg = await asyncio.wait_for(llm.ainvoke(messages), timeout)
        else:
            msg = await llm.ainvoke(messages)
        data = parse_json_object(msg.text)      # 容忍代码围栏;失败抛 ValueError
        # 字段必须真字符串(qa_extract 严格先例):dict/数值 str() 收敛成 "{'a': 1}"/"123" 当检索词,不如回退
        raw_normalized = data.get("normalized")
        normalized = raw_normalized.strip() if isinstance(raw_normalized, str) and raw_normalized.strip() else query
        raw_synonyms = data.get("synonyms")
        if not isinstance(raw_synonyms, list):  # 非 list(字符串/数值/null)→ 降级 [],不按字符迭代
            raw_synonyms = []
        synonyms = [s.strip() for s in raw_synonyms if isinstance(s, str) and s.strip()][:5]
        return RewriteResult(normalized, synonyms)
    except Exception:                            # noqa: BLE001 — 降级契约,见模块 docstring
        return RewriteResult(query, [])
