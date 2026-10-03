# tests/test_corpus_shape.py
"""语料形态钉子(非集成,纯函数):data/knowledge/*.md 走真 chunker 的产出形态。

从 tests/test_build_knowledge.py 平移出来的形态断言——不碰 DB,放这里让文档/映射改动在
`pytest -m "not integration"` 就红,不必等真 MySQL 拉起。
"""
from pathlib import Path

from app.jobs.build_knowledge import content_type_for
from app.knowledge.chunker import Chunk, chunk_document

DATA = Path(__file__).resolve().parents[1] / "data" / "knowledge"


def _chunks(name: str) -> list[Chunk]:
    path = DATA / name
    return chunk_document(path.read_text(encoding="utf-8"), content_type=content_type_for(path))


def test_landmark_questions_present():
    """评估集靶子所在节在真语料产出里存在(退货政策 A 桶 / 商品FAQ 桶)。"""
    assert any(c.questions == "退换货运费承担" for c in _chunks("退货政策.md"))
    assert any(c.questions == "运费怎么算" for c in _chunks("商品FAQ.md"))


def test_after_sales_table_chunk_shape():
    """售后手册「常见问题处理时限」表格形态:327 字 < 500 → 恰 1 块。

    表头完整 + 14 行一行不丢(13 个换行 = 表头/分隔行 + 12 数据行);
    超长表格的按行拆多块行为由 chunker 单测用合成长表守护,这里只钉真语料形态。
    """
    table_chunks = [c for c in _chunks("售后手册.md") if c.questions == "常见问题处理时限"]
    assert len(table_chunks) == 1, "表长超 500 会拆块,形态变了须同步重钉"
    answer = table_chunks[0].answer
    assert answer.startswith("| 问题类型 | 首次响应 | 处理时限 |")   # 表头行在
    assert "| 退款 | 2 小时 | 3 个工作日 |" in answer               # 首行数据在
    assert "| 其他 | 4 小时 | 7 个工作日 |" in answer               # 末行数据在
    assert answer.count("\n") == 13                                 # 12 数据行一行不丢


def test_total_chunk_count():
    """四份文档总块数:README/评估锚点引用的 43 块,改语料即红。"""
    counts = {p.name: len(_chunks(p.name)) for p in sorted(DATA.glob("*.md"))}
    assert sum(counts.values()) == 43, f"语料块数变化须同步 README 与评估锚点: {counts}"


def test_content_type_mapping():
    """生产实参形态(相对路径,同 build_knowledge --data-dir 默认/routes_kb 材料页)与兜底。"""
    assert content_type_for(Path("data/knowledge/商品规格手册.md")) == "manual"
    assert content_type_for(Path("x/未知.md")) == "policy"
