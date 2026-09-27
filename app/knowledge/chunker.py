# app/knowledge/chunker.py
"""section 树 → chunk 列表(spec §4 四规则的唯一实现,纯函数可单测)。"""
import re
from dataclasses import dataclass

from app.knowledge.loader import Section, parse_markdown
from app.knowledge.texts import is_key_clause

__all__ = ["Chunk", "chunk_document", "extract_blocks", "split_table", "split_with_overlap"]

_SENTENCE_ENDS = "。！？；!?;"  # 中文全角四 + 半角三(spec §4 句读集;两类并存防「归一化丢失」复发)


@dataclass
class Chunk:
    category: str
    questions: str
    answer: str
    section_path: str
    content_type: str
    is_key_clause: bool


# ── 规则 2/3:递归切分 + 句界重叠 ──

def _recursive_pieces(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text] if text.strip() else []
    for sep in ("\n\n", "\n"):
        if sep in text:
            out: list[str] = []
            for part in text.split(sep):
                out.extend(_recursive_pieces(part, max_chars))
            return out
    # 句读切(保留句读结尾)
    sents = re.findall(rf"[^{_SENTENCE_ENDS}]*[{_SENTENCE_ENDS}]|[^{_SENTENCE_ENDS}]+$", text)
    out = []
    for s in (x.strip() for x in sents):
        if not s:
            continue
        if len(s) > max_chars:  # 单句超长 → 硬切
            out.extend(s[i : i + max_chars] for i in range(0, len(s), max_chars))
        else:
            out.append(s)
    return out


def _overlap_tail(prev_chunk: str, overlap_chars: int) -> str:
    """上一块尾部做重叠段:从段内第一个句读之后开始(起点整句);无句读放弃重叠。"""
    if overlap_chars <= 0:
        return ""  # -0 == 0 切片会返回整块:0 配置须显式短路,否则静默变最大重叠
    tail = prev_chunk[-overlap_chars:]
    for i, ch in enumerate(tail):
        if ch in _SENTENCE_ENDS:
            return tail[i + 1 :]
    return ""


def split_with_overlap(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """单块长可达 max_chars + overlap_chars(重叠头部上溢),下游嵌入预算按此计。"""
    pieces = [p for p in (x.strip() for x in _recursive_pieces(text, max_chars)) if p]
    # 相邻碎片合并到 ≤max,提升块密度
    merged: list[str] = []
    for p in pieces:
        if merged and len(merged[-1]) + 1 + len(p) <= max_chars:
            merged[-1] += "\n" + p
        else:
            merged.append(p)
    if len(merged) <= 1:
        return merged
    # 不变量:重叠段取自 merged[i-1](重叠拼接前的块),而非上一「输出」块——
    # 输出块 = 重叠段 + 本体,再取其尾会把旧重叠再带一份,重叠逐块滚雪球增长
    return [merged[0]] + [_overlap_tail(merged[i - 1], overlap_chars) + merged[i] for i in range(1, len(merged))]


# ── 规则 4:表格块识别与按行切(每块复制表头) ──

def extract_blocks(body: str) -> list[tuple[str, str]]:
    """正文 → [("text"|"table", 内容)],表格不与文本混块。"""
    blocks: list[tuple[str, str]] = []
    buf: list[str] = []
    in_table = False

    def flush(kind: str) -> None:
        if buf:
            content = "\n".join(buf).strip()
            if content:
                blocks.append((kind, content))
            buf.clear()

    for line in body.splitlines():
        if line.lstrip().startswith("|"):
            if not in_table:
                flush("text")
                in_table = True
            buf.append(line)
        else:
            if in_table:
                flush("table")
                in_table = False
            buf.append(line)
    flush("table" if in_table else "text")
    return blocks


def split_table(table: str, max_chars: int) -> list[str]:
    """超长表格按行分组;每块首两行 = 表头行 + 分隔行(复制表头)。"""
    lines = [ln for ln in table.splitlines() if ln.strip()]
    header = "\n".join(lines[:2]) if len(lines) >= 2 else lines[0] if lines else ""
    body_lines = lines[2:] if len(lines) >= 2 else []
    out: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in body_lines:
        if cur and cur_len + 1 + len(line) > max_chars - len(header) - 1:
            out.append(header + "\n" + "\n".join(cur))
            cur, cur_len = [], 0
        cur.append(line)
        cur_len += len(line) + 1
    if cur:
        out.append(header + "\n" + "\n".join(cur))
    return out if out else ([header] if header else [])


# ── 规则 1:字段填充 + 组装 ──

def chunk_document(doc_text: str, content_type: str, max_chars: int = 500, overlap_chars: int = 80) -> list[Chunk]:
    """文档 → chunk 列表(顺序 = 树深度优先)。

    questions=本节标题;category=上级标题路径(根节回退文档 H1);
    answer=本节正文;section_path=完整路径(元数据)。
    """
    def walk(section: Section, parent_path: list[str]) -> list[Chunk]:
        path = parent_path + [section.title]
        chunks: list[Chunk] = []
        body = section.body()
        if body:
            category = " > ".join(parent_path) if parent_path else section.title
            pieces: list[str] = []
            for kind, content in extract_blocks(body):
                if kind == "table":
                    pieces.extend(split_table(content, max_chars))
                else:
                    pieces.extend(split_with_overlap(content, max_chars, overlap_chars))
            for piece in pieces:
                chunks.append(Chunk(
                    category=category,
                    questions=section.title,
                    answer=piece,
                    section_path=" > ".join(path),
                    content_type=content_type,
                    is_key_clause=is_key_clause(piece),
                ))
        for child in section.children:
            chunks.extend(walk(child, path))
        return chunks

    roots = parse_markdown(doc_text)
    out: list[Chunk] = []
    for root in roots:
        out.extend(walk(root, []))
    return out
