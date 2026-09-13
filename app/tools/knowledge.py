# app/tools/knowledge.py
"""FAQ 检索工具:LIKE 查 faq 表;未命中给模型明确提示。"""
import json

from langchain_core.tools import tool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.faqs import FaqRepo


def make_query_faq(session_factory: async_sessionmaker[AsyncSession]):
    @tool
    async def query_faq(keyword: str) -> str:
        """按关键词检索平台常见问题(FAQ)。用户问退换货、发货、发票等政策类问题时必须先调用。
        Args:
          keyword: 问题核心词,2-6 个字,如「退货」「发票」
        """
        async with session_factory() as session:
            rows = await FaqRepo(session).search_like(keyword)
        if not rows:
            return json.dumps({"results": [], "hint": "未命中,请按平台一般规则回答并说明仅供参考"},
                              ensure_ascii=False)
        return json.dumps({"results": [
            {"question": r.question, "answer": r.answer, "category": r.category} for r in rows
        ]}, ensure_ascii=False)

    return query_faq
