# app/knowledge/query_expand.py
"""Query 扩写(ch06):售后子流程订单相关问法,一句问题扩成多条侧重点不同的检索查询,
只作用于检索侧(多路检索后按 chunk_id 去重合并),不落库不拆存。

扩写是增益不是闸门:解析失败/契约不符/上游异常一律降级为 `[question]` 单查询,绝不挡检索。
契约(spec §5.3):强制 JSON `{"queries": [...]}`,2-4 条、每条 ≤30 字;prompt 侧规则见
`QUERY_EXPAND_SYSTEM_PROMPT`,本模块只钉解析与降级。

`max_queries < 1` 视为无效上限:截断到 0 条毫无用处(检索会退化成零路),防御性地直接返回
`[question]` 且不外呼——不浪费一次模型调用。
"""
from typing import TYPE_CHECKING

from langchain_core.messages import HumanMessage, SystemMessage

from app.graph.prompts import QUERY_EXPAND_SYSTEM_PROMPT
from app.knowledge.query_rewrite import parse_json_object

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

__all__ = ["expand_query"]


async def expand_query(llm: "BaseChatModel", question: str, order_summary: str = "",
                       max_queries: int = 4) -> list[str]:
    """扩写成功 → 非空字符串、原序去重、≤max_queries;任何失败 → `[question]` 逐字。绝不向上抛。

    order_summary 非空(去空白后)才渲染进 Human 消息;空串/纯空白不出现「订单摘要」段,
    避免给模型递一个空壳语境。
    """
    if max_queries < 1:
        return [question]
    try:
        parts = [f"用户问题:{question}"]
        if isinstance(order_summary, str) and order_summary.strip():
            parts.append(f"订单摘要:{order_summary}")
        msg = await llm.ainvoke([SystemMessage(content=QUERY_EXPAND_SYSTEM_PROMPT),
                                 HumanMessage(content="\n\n".join(parts))])
        data = parse_json_object(_response_text(msg))   # 容忍代码围栏/散文;失败抛 ValueError
        raw_queries = data.get("queries")
        if not isinstance(raw_queries, list):   # 字符串/dict/None → 降级,不按字符迭代
            return [question]
        queries: list[str] = []
        seen: set[str] = set()
        for item in raw_queries:                # 先滤非字符串/空串,再原序去重,最后截断
            if not isinstance(item, str) or not item.strip():
                continue
            query = item.strip()
            if query in seen:
                continue
            seen.add(query)
            queries.append(query)
        return queries[:max_queries] if queries else [question]
    except Exception:  # noqa: BLE001 —— 降级契约,见模块 docstring
        return [question]


def _response_text(response: object) -> str:
    """LLM 输出归一成文本:真模型回 AIMessage,RunnableLambda fake 直接回字符串。

    与 app/graph/nodes/preprocess.py 同款:图任务注入的 fake 常是直接返回 JSON 字符串的
    RunnableLambda,只认 .text 会把这类输入静默降级成单查询(fake 形态下测不出扩写)。
    """
    content = getattr(response, "content", response)
    return content if isinstance(content, str) else str(content)
