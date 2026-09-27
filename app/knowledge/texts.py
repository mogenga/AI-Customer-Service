# app/knowledge/texts.py
"""向量化文本拼装与归一化纯函数(无 IO,可单测)。

向量化文本 = category + questions + answer 三格拼接(spec §1.3);
其余字段(section_path/content_type/is_key_clause/前后指针)只存不进向量。
"""
import re
import unicodedata

__all__ = [
    "build_vector_text", "is_key_clause", "normalize_text", "split_questions",
]

# 硬性条款词表 + 时限句式(spec §4.5:规则打标,不做 LLM 判定)
_KEY_CLAUSE_WORDS = ("不予", "不接受", "禁止", "必须", "仅", "不支持", "无法办理")
_KEY_CLAUSE_RE = re.compile(r"\d+\s*天[内外]")


def build_vector_text(category: str, questions: str, answer: str) -> str:
    """三格拼一段文本喂嵌入模型,分隔用换行保持字段边界。"""
    return f"{category}\n{questions}\n{answer}"


def normalize_text(text: str) -> str:
    """去重比对用的归一化:NFKC 折叠全半角、去首尾、连续空白折叠成单个空格、转小写。"""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text.strip()).lower()


def split_questions(questions: str) -> list[str]:
    """questions 字段按换行拆成多条问法,空行跳过(去重匹配目标,spec §6.4)。"""
    return [line.strip() for line in questions.splitlines() if line.strip()]


def is_key_clause(text: str) -> bool:
    """硬性条款判定:词表命中或「N 天内/外」时限句式。"""
    return any(w in text for w in _KEY_CLAUSE_WORDS) or bool(_KEY_CLAUSE_RE.search(text))
