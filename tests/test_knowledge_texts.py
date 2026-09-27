# tests/test_knowledge_texts.py
"""texts.py 纯函数:拼向量文本、归一化、问法拆分、关键条款判定。"""
from app.knowledge.texts import (
    build_vector_text, is_key_clause, normalize_text, split_questions,
)


def test_build_vector_text_three_fields():
    text = build_vector_text("退货政策", "7天无理由退货", "签收后7天内可申请。")
    assert text == "退货政策\n7天无理由退货\n签收后7天内可申请。"


def test_normalize_text_collapses_whitespace_and_lower():
    assert normalize_text("  邮费  多少？\n") == "邮费 多少？"
    assert normalize_text("FAQ") == "faq"


def test_split_questions_skips_blank_lines():
    assert split_questions("问法一\n\n问法二\n") == ["问法一", "问法二"]


def test_is_key_clause_matches():
    assert is_key_clause("签收后 7 天内可退货")
    assert is_key_clause("特殊情况不予退货")
    assert is_key_clause("必须原包装")
    assert not is_key_clause("欢迎选购我们的商品")
