# app/knowledge/loader.py
"""Markdown → section 树:按 #/##/### 标题层级结构感知解析。

约定:代码围栏(```)内的 # 行不是标题;首个标题前的散行忽略(样例文档都以 H1 开头);
H1 当文档根,根的 title 兼作文档级分类名(category 回退用,spec §4.1)。
"""
from dataclasses import dataclass, field

_HEADING_PREFIX = "#"


@dataclass
class Section:
    level: int
    title: str
    lines: list[str] = field(default_factory=list)      # 本节直接正文(不含子节)
    children: list["Section"] = field(default_factory=list)
    _path: list[str] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._path = [self.title]

    def path(self) -> list[str]:
        """标题路径含自身;根在首位。构建时由 parse_markdown 赋值,手工拼树不会自动接线。"""
        return list(self._path)

    def body(self) -> str:
        return "\n".join(self.lines).strip()


def parse_markdown(text: str) -> list[Section]:
    roots: list[Section] = []
    stack: list[Section] = []          # 当前祖先链
    fence = False                      # ``` 围栏状态
    for raw in text.splitlines():
        stripped = raw.strip()
        if stripped.startswith("```"):
            fence = not fence
        if not fence and stripped.startswith(_HEADING_PREFIX):
            marks = len(stripped) - len(stripped.lstrip("#"))
            if 1 <= marks <= 6 and stripped[marks : marks + 1] in (" ", ""):
                title = stripped.lstrip("#").strip()
                section = Section(level=marks, title=title)
                while stack and stack[-1].level >= marks:
                    stack.pop()
                if stack:
                    section._path = stack[-1]._path + [title]
                    stack[-1].children.append(section)
                else:
                    roots.append(section)
                stack.append(section)
                continue
        if stack:
            stack[-1].lines.append(raw)
        # 首个标题前的散行:忽略
    return roots
