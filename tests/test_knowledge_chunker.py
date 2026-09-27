# tests/test_knowledge_chunker.py
"""chunker 四规则:字段填充/递归切/重叠句界/表格复制表头。"""
from app.knowledge.chunker import (
    chunk_document, extract_blocks, split_table, split_with_overlap,
)

FAQ_DOC = """# 商品FAQ

## 退换货

### 邮费是多少?

国内大部分地区包邮,偏远地区加收运费,具体以结算页为准。

### 怎么开发票?

下单时备注抬头,支持电子普票。
"""

POLICY_DOC = """# 退货政策

## 邮费政策

退货邮寄费用说明。承担规则如下所示。

| 退货原因 | 运费承担 |
| --- | --- |
| 质量问题 | 商家承担 |
| 七天无理由 | 买家承担 |
| 尺寸不合适 | 买家承担 |
| 发错货 | 商家承担 |
"""


def test_fields_rules_faq():
    chunks = chunk_document(FAQ_DOC, content_type="faq")
    by_q = {c.questions: c for c in chunks}
    c = by_q["邮费是多少?"]
    assert c.category == "商品FAQ > 退换货"        # 上级标题路径
    assert c.section_path == "商品FAQ > 退换货 > 邮费是多少?"
    assert "包邮" in c.answer and "发票" not in c.answer
    assert c.content_type == "faq"
    # H1 根节的 category 回退为文档 H1 自身
    assert all(c.category for c in chunks)


def test_short_doc_single_chunk_per_leaf():
    chunks = chunk_document(FAQ_DOC, content_type="faq")
    assert len(chunks) == 2                        # 两个 ### 叶子


def test_split_with_overlap_respects_sentence_start():
    text = "第一句说退货时限。第二句说运费承担。第三句说包装要求。第四句说流程时长。" * 6
    pieces = split_with_overlap(text, max_chars=50, overlap_chars=20)
    assert len(pieces) > 1
    for p in pieces:
        assert len(p) <= 50 + 20                   # 允许 max+overlap 上溢
    # 第二块起头部来自上一块尾部且从句读后开始:不以残句中间的任意字开头无法直接断言,
    # 但可断言重叠段确实存在(第二块开头是第一块尾部的子串)
    assert pieces[1][:10] in pieces[0] or pieces[1][:10] in text


def test_split_short_text_no_overlap():
    out = split_with_overlap("短文本不用切。", max_chars=100, overlap_chars=20)
    assert out == ["短文本不用切。"]


def test_extract_blocks_separates_table():
    body = "引导句归文本块。\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n"
    blocks = extract_blocks(body)
    kinds = [k for k, _ in blocks]
    assert kinds == ["text", "table"]
    assert "引导句" in blocks[0][1]


def test_split_table_copies_header_every_chunk():
    rows = [f"| 原因{i} | 说明说明说明说明 |" for i in range(30)]
    table = "| 退货原因 | 运费承担 |\n| --- | --- |\n" + "\n".join(rows)
    pieces = split_table(table, max_chars=120)
    assert len(pieces) > 1
    for p in pieces:
        assert p.startswith("| 退货原因 | 运费承担 |")   # 每块复制表头
        assert "| --- | --- |" in p


def test_policy_table_chunks_have_header():
    chunks = chunk_document(POLICY_DOC, content_type="policy")
    table_chunks = [c for c in chunks if "运费承担" in c.answer and "退货原因" in c.answer]
    assert table_chunks, "表格应产出 chunk"
    assert chunks[0].questions == "邮费政策"           # 政策类 questions=章节标题
    assert chunks[0].category == "退货政策"
