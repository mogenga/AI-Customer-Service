"""loader:标题层级 → section 树;代码围栏内的 # 不是标题;正文归属正确。"""
from app.knowledge.loader import Section, parse_markdown

DOC = """# 退货政策

总则内容。

## 7天无理由退货

签收后 7 天内可申请。

### 特殊商品

定制商品不支持。

## 邮费政策

包邮门槛说明。
"""

CODE_DOC = """# 手册

```python
# 这不是标题
print("hi")
```

## 正常节

内容。
"""


def test_parse_tree_structure():
    roots = parse_markdown(DOC)
    assert [r.title for r in roots] == ["退货政策"]
    root = roots[0]
    assert root.body() == "总则内容。"
    assert [c.title for c in root.children] == ["7天无理由退货", "邮费政策"]
    special = root.children[0].children[0]
    assert special.title == "特殊商品"
    assert special.path() == ["退货政策", "7天无理由退货", "特殊商品"]


def test_body_excludes_children_content():
    roots = parse_markdown(DOC)
    root = roots[0]
    assert "签收后" not in root.body()          # 子节正文不混进父节
    assert "包邮门槛" in root.children[1].body()


def test_code_fence_hash_not_heading():
    roots = parse_markdown(CODE_DOC)
    assert [r.title for r in roots] == ["手册"]
    assert [c.title for c in roots[0].children] == ["正常节"]


def test_level_skip_attaches_to_nearest_ancestor():
    roots = parse_markdown("# A\n\nintro\n\n### skip\n\nbody\n")
    assert roots[0].children[0].path() == ["A", "skip"]


def test_crlf_body_normalized():
    roots = parse_markdown("# T\r\n\r\n正文\r\n")
    assert roots[0].body() == "正文"


def test_section_defaults():
    s = Section(level=1, title="t")
    assert s.lines == [] and s.children == [] and s.path() == ["t"]
