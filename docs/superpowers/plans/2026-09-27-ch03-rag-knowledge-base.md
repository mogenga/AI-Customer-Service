# ch03 RAG 知识库(向量语义检索)实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 `query_faq` 从 LIKE 查表升级为 BGE-M3 + Milvus dense 向量语义检索,配套离线建库(Markdown 结构感知切分 + 历史对话挖 QA)与 MySQL 权威源双写,工具入参出参契约不变。

**Architecture:** 两条产线(Markdown 建库 / 对话挖矿)汇入同一个「向量化+回填」Phase B:MySQL `knowledge_chunks` 记 pending → SiliconFlow bge-m3 批量嵌入 → Milvus `knowledge` 集合 upsert(pk=MySQL id)→ 事务回填 vector_id 置 done。在线 `query_faq`:问题向量 → Milvus Top-K 拿 id → MySQL 回查拼出参(权威源落地)。断点续跑靠 status=pending 捞批 + Milvus upsert 幂等。

**Tech Stack:** pymilvus(AsyncMilvusClient,新增)、langchain-openai `OpenAIEmbeddings`(已有依赖,SiliconFlow OpenAI 兼容端点)、SQLAlchemy 2 async + asyncmy(已有)、pytest + integration marker(已有)。spec:`docs/superpowers/specs/2026-09-27-ch03-rag-knowledge-base-design.md`。

**已核实的 API 事实(实现时不必再查,除非依赖版本漂移):**
- `AsyncMilvusClient(uri)` 支持 async 上下文管理;`create_collection(name, dimension=1024, primary_field_name="id", id_type="int", vector_field_name="vector", metric_type="COSINE", auto_id=False)` 快速路径直接建极简 schema;`upsert(name, data=[{"id": int, "vector": [...]}])` 按 pk 覆盖(insert 不查重 pk,禁止用);`search(name, data=[[vec]], limit=k)` 返回 `List[List[dict]]`,hit dict 带 `"id"`/`"distance"`
- `OpenAIEmbeddings(model=..., api_key=..., base_url=..., check_embedding_ctx_length=False)`,`await aembed_documents(texts)` / `await aembed_query(text)`;第三方兼容端点必须 `check_embedding_ctx_length=False` 跳过 tiktoken 切分
- SiliconFlow bge-m3 固定 1024 维,已知偶发 200 但空/非法向量 → embed 后必须校验维度/非空,坏向量当批中止走重跑闭环

**通用规约(每个任务都适用):**
- 测试命名与分层沿用现有:`tests/test_*.py`;集成测试用 `session_factory` fixture(conftest 已有,MySQL 探活自动 skip);Milvus 集成测试加 `milvus_store` fixture(本计划 T8 会加进 conftest,探活 19530 自动 skip)
- 每个任务的最后一步 = 追记 dev-notes + commit。**dev-notes 追记写进提交步骤**(ch02 违规自首的改进承诺):在 `dev-notes/ch03.md` 的「任务流水」小节追加一行 `- [x] T#:一句话结果(要点/翻车)`;commit message 中文、以 `Co-Authored-By: Claude Code <noreply@anthropic.com>` 结尾
- 全链路 async;repos 只说数据语义;工具执行层异常由 ToolRegistry 兜底,`query_faq` 内部不 try/except 吞异常
- 跑测试命令统一 `uv run pytest ...`(cwd=仓库根)

---

### Task 1: 基建——依赖、配置、compose 起 Milvus

**Files:**
- Modify: `pyproject.toml`(uv add 产出)
- Modify: `app/core/config.py`(配置段)
- Modify: `.env.example`
- Modify: `docker-compose.yml`
- Test: `tests/test_config.py`(追加)

- [ ] **Step 1: 加依赖与配置字段**

```bash
uv add pymilvus
```

`app/core/config.py` 的 Settings 末尾追加:

```python
    # ── ch03:向量检索 ──
    embed_base_url: str = "https://api.siliconflow.cn/v1"
    embed_api_key: str = ""          # 在线路径必填,缺 key 时建库/检索会在调 API 处失败
    embed_model: str = "BAAI/bge-m3"
    embed_dim: int = 1024
    milvus_uri: str = "http://127.0.0.1:19530"
    milvus_collection: str = "knowledge"
    chunk_max_chars: int = 500       # 单块上限(字)
    chunk_overlap_chars: int = 80    # 相邻块重叠(字)
    embed_batch_size: int = 64       # Phase B 每批向量化条数
    faq_top_k: int = 3               # query_faq 召回条数,与 ch02 LIKE limit=3 对齐
    mine_batch_sessions: int = 20    # 挖矿每批会话数
```

- [ ] **Step 2: `.env.example` 追加段**

```
# ── ch03:向量检索(SiliconFlow bge-m3 + Milvus)──
# EMBED_API_KEY 必填:https://cloud.siliconflow.cn 注册,bge-m3 在免费额度内
EMBED_BASE_URL=https://api.siliconflow.cn/v1
EMBED_API_KEY=sk-your-key-here
EMBED_MODEL=BAAI/bge-m3
MILVUS_URI=http://127.0.0.1:19530
MILVUS_COLLECTION=knowledge
CHUNK_MAX_CHARS=500
CHUNK_OVERLAP_CHARS=80
EMBED_BATCH_SIZE=64
FAQ_TOP_K=3
MINE_BATCH_SESSIONS=20
```

- [ ] **Step 3: docker-compose.yml 加 milvus/etcd/minio,并挂 ch03.sql**

mysql 服务的 volumes 列表加一行 `- ./sql/ch03.sql:/docker-entrypoint-initdb.d/02-ch03.sql:ro`(新克隆首建卷时自动建表;存量卷用 Step 6 手工灌)。顶层 services 追加:

```yaml
  etcd:
    image: quay.io/coreos/etcd:v3.5.18
    container_name: cs-ch03-etcd
    environment:
      ETCD_AUTO_COMPACTION_MODE: revision
      ETCD_AUTO_COMPACTION_RETENTION: "1000"
      ETCD_QUOTA_BACKEND_BYTES: "4294967296"
    command: etcd -advertise-client-urls=http://etcd:2379 -listen-client-urls http://0.0.0.0:2379 --data-dir /etcd
    volumes:
      - cs_etcd_data:/etcd

  minio:
    image: minio/minio:RELEASE.2024-05-28T17-19-04Z
    container_name: cs-ch03-minio
    environment:
      MINIO_ACCESS_KEY: minioadmin
      MINIO_SECRET_KEY: minioadmin
    command: minio server /minio_data
    volumes:
      - cs_minio_data:/minio_data

  milvus:
    image: milvusdb/milvus:v2.5.4
    container_name: cs-ch03-milvus
    command: ["milvus", "run", "standalone"]
    environment:
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
    ports:
      - "19530:19530"
      - "9091:9091"
    volumes:
      - cs_milvus_data:/var/lib/milvus
    depends_on: [etcd, minio]
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9091/healthz"]
      interval: 5s
      timeout: 3s
      retries: 30

volumes:
  cs_mysql_data:   # 已有,保留
  cs_etcd_data:
  cs_minio_data:
  cs_milvus_data:
```

注:镜像 tag 拉取失败时换可用 tag(milvus v2.5.x 系),属版本微调不属选型变更;quay.io 拉不动可配镜像加速。

- [ ] **Step 4: config 测试追加**

`tests/test_config.py` 追加(沿用该文件的 `_base_kwargs(_env_file=None)` 封闭模式,不碰 get_settings):

```python
def test_ch03_settings_defaults():
    s = Settings(**_base_kwargs())
    assert s.embed_base_url == "https://api.siliconflow.cn/v1"
    assert s.embed_model == "BAAI/bge-m3"
    assert s.embed_dim == 1024
    assert s.milvus_collection == "knowledge"
    assert s.faq_top_k == 3
```

- [ ] **Step 5: 起服务并验证**

```bash
docker compose up -d
docker compose ps          # mysql/etcd/minio/milvus 全 healthy(milvus 首次拉起较慢)
uv run python -c "from pymilvus import AsyncMilvusClient; print('pymilvus ok')"
```

存量 MySQL 卷手工灌 ch03 表(只需一次):

```bash
docker exec -i cs-ch02-mysql mysql -uroot -pcs_root_2026 ai_customer_service < sql/ch03.sql
docker exec cs-ch02-mysql mysql -uroot -pcs_root_2026 ai_customer_service -e "SHOW TABLES LIKE 'knowledge_chunks'; SHOW TABLES LIKE 'qa_extraction_staging';"
```

Expected: 两表都在。

- [ ] **Step 6: 全量测试回归**

```bash
uv run pytest -q
```

Expected: 全绿(ch02 的 100 passed 基线 + 新 config 用例)。

- [ ] **Step 7: dev-notes 追记 + commit**

```bash
git add -A && git commit -m "feat(ch03): 基建——pymilvus 依赖、向量检索配置段、compose 起 milvus/etcd/minio、ch03.sql 挂载

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 2: ORM 两表对齐 + texts.py 纯函数

**Files:**
- Modify: `app/db/models.py`(追加两个 ORM)
- Create: `app/knowledge/__init__.py`、`app/knowledge/texts.py`
- Test: `tests/test_knowledge_texts.py`

- [ ] **Step 1: 写失败测试**

```python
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
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_knowledge_texts.py -q`
Expected: FAIL(ModuleNotFoundError: app.knowledge)

- [ ] **Step 3: 实现**

`app/knowledge/__init__.py` 空文件。`app/knowledge/texts.py`:

```python
# app/knowledge/texts.py
"""向量化文本拼装与归一化纯函数(无 IO,可单测)。

向量化文本 = category + questions + answer 三格拼接(spec §1.3);
其余字段(section_path/content_type/is_key_clause/前后指针)只存不进向量。
"""
import re

__all__ = [
    "build_vector_text", "is_key_clause", "normalize_text", "split_questions",
]

# 硬性条款词表 + 时限句式(spec §4.5:规则打标,不做 LLM 判定)
_KEY_CLAUSE_WORDS = ("不予", "不接受", "禁止", "必须", "仅", "无法办理")
_KEY_CLAUSE_RE = re.compile(r"\d+\s*天[内外]")


def build_vector_text(category: str, questions: str, answer: str) -> str:
    """三格拼一段文本喂嵌入模型,分隔用换行保持字段边界。"""
    return f"{category}\n{questions}\n{answer}"


def normalize_text(text: str) -> str:
    """去重比对用的归一化:去首尾、连续空白折叠成单个空格、转小写。"""
    return re.sub(r"\s+", " ", text.strip()).lower()


def split_questions(questions: str) -> list[str]:
    """questions 字段按换行拆成多条问法,空行跳过(去重匹配目标,spec §6.4)。"""
    return [line.strip() for line in questions.splitlines() if line.strip()]


def is_key_clause(text: str) -> bool:
    """硬性条款判定:词表命中或「N 天内/外」时限句式。"""
    return any(w in text for w in _KEY_CLAUSE_WORDS) or bool(_KEY_CLAUSE_RE.search(text))
```

`app/db/models.py` 追加(严格对齐 sql/ch03.sql,注释风格沿用文件头):

```python
class KnowledgeChunkORM(Base):
    __tablename__ = "knowledge_chunks"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    category: Mapped[str] = mapped_column(String(255))
    questions: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    section_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    content_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    is_key_clause: Mapped[int] = mapped_column(TINYINT(1), nullable=False, default=0)
    prev_chunk_id: Mapped[int | None] = mapped_column(
        BIGINT(unsigned=True), ForeignKey("knowledge_chunks.id"), nullable=True
    )
    next_chunk_id: Mapped[int | None] = mapped_column(
        BIGINT(unsigned=True), ForeignKey("knowledge_chunks.id"), nullable=True
    )
    vector_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    vectorize_status: Mapped[str] = mapped_column(ENUM("pending", "done"), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())


class QaStagingORM(Base):
    __tablename__ = "qa_extraction_staging"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    batch_no: Mapped[str] = mapped_column(String(64), index=True)
    source_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(ENUM("extracted", "kept", "discarded"), default="extracted")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
```

(imports 补 `TINYINT`。)

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_knowledge_texts.py -q`
Expected: PASS

- [ ] **Step 5: dev-notes 追记 + commit**

```bash
git add -A && git commit -m "feat(ch03): knowledge_chunks/qa_extraction_staging ORM 对齐 DDL + texts 纯函数

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: loader.py——Markdown 标题树解析

**Files:**
- Create: `app/knowledge/loader.py`
- Test: `tests/test_knowledge_loader.py`

- [ ] **Step 1: 写失败测试**

````python
# tests/test_knowledge_loader.py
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


def test_section_defaults():
    s = Section(level=1, title="t")
    assert s.lines == [] and s.children == [] and s.path() == ["t"]
````

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_knowledge_loader.py -q`
Expected: FAIL(No module named app.knowledge.loader)

- [ ] **Step 3: 实现 `app/knowledge/loader.py`**

```python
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

    def path(self) -> list[str]:
        """标题路径含自身;根在首位。构建时由 parse_markdown 赋值。"""
        return self._path

    body_path: list[str] = field(default_factory=list, repr=False)  # 兼容字段占位

    def __post_init__(self) -> None:
        self._path = [self.title]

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
                    section._path = [title]
                    roots.append(section)
                stack.append(section)
                continue
        if stack:
            stack[-1].lines.append(raw)
        # 首个标题前的散行:忽略
    return roots
```

(注:删除占位 `body_path` 字段——它没用,写实现时不要带;`path()` 直接返回 `self._path`。此处代码以测试为准,多写必删。)

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_knowledge_loader.py -q`
Expected: PASS(4 passed)

- [ ] **Step 5: dev-notes 追记 + commit**

```bash
git add -A && git commit -m "feat(ch03): Markdown 标题树解析 loader(围栏感知/路径构建)

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: chunker.py——结构感知切分四规则

**Files:**
- Create: `app/knowledge/chunker.py`
- Test: `tests/test_knowledge_chunker.py`

**算法钉死(spec §4):**
1. 字段:`questions`=本节标题、`category`=上级路径(`" > "` 连接;根节无上级 → 回退文档 H1)、`answer`=本节正文、`section_path`=完整路径
2. 超长递归:分隔符层级 `\n\n → \n → 句读(。!?;) → 硬切`
3. 重叠:下一块头部拼上一块尾部 ≤overlap 字符,**从重叠段内第一个句读之后开始**(起点整句);重叠段无句读则放弃重叠
4. 表格:连续 `|` 行为表格块;表格按行分组,每块复制「表头行+分隔行」;表格不与文本混块

- [ ] **Step 1: 写失败测试**

```python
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
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_knowledge_chunker.py -q`
Expected: FAIL(No module named)

- [ ] **Step 3: 实现 `app/knowledge/chunker.py`**

```python
# app/knowledge/chunker.py
"""section 树 → chunk 列表(spec §4 四规则的唯一实现,纯函数可单测)。"""
import re
from dataclasses import dataclass

from app.knowledge.loader import Section, parse_markdown
from app.knowledge.texts import is_key_clause

__all__ = ["Chunk", "chunk_document", "extract_blocks", "split_table", "split_with_overlap"]

_SENTENCE_ENDS = "。!?;!?;"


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
    tail = prev_chunk[-overlap_chars:]
    for i, ch in enumerate(tail):
        if ch in _SENTENCE_ENDS:
            return tail[i + 1 :]
    return ""


def split_with_overlap(text: str, max_chars: int, overlap_chars: int) -> list[str]:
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
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_knowledge_chunker.py -q`
Expected: PASS(7 passed)

- [ ] **Step 5: dev-notes 追记 + commit**

```bash
git add -A && git commit -m "feat(ch03): chunker 四规则——结构感知字段/递归切分/句界重叠/表格复制表头

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 5: KnowledgeChunkRepo(双写权威源侧)

**Files:**
- Create: `app/repositories/knowledge_chunks.py`
- Modify: `tests/conftest.py`(追加 `clean_knowledge_tables` fixture)
- Test: `tests/test_knowledge_chunks_repo.py`(集成,真 MySQL)

**测试隔离(必须做):** MySQL 是持久共享库且 pytest 按文件名字母序收集,ch03 测试间会互相污染(如 `test_build_knowledge` 先跑会留 pending 行,`test_knowledge_chunks_repo` 的捞批断言必炸)。对策:conftest 提供 `clean_knowledge_tables` fixture(测前 DELETE 两表),ch03 每个集成测试模块用 autouse fixture 挂上 + `pytestmark = pytest.mark.integration`。

- [ ] **Step 1: conftest 追加清表 fixture**

`tests/conftest.py` 末尾追加:

```python
@pytest.fixture
async def clean_knowledge_tables(session_factory):
    """ch03 集成测试表隔离:每测试前清空两表(persistent DB 共享,防跨文件字母序污染)。

    注意:跑过 ch03 集成测试后知识表会被清空/只剩测试残留,演示验收前需重跑 build_knowledge。
    """
    from sqlalchemy import text

    async with session_factory() as s:
        await s.execute(text("DELETE FROM qa_extraction_staging"))
        await s.execute(text("DELETE FROM knowledge_chunks"))
        await s.commit()
    yield
```

- [ ] **Step 2: 写失败测试**

```python
# tests/test_knowledge_chunks_repo.py
"""knowledge_chunks 仓:插入/查重/捞 pending/回填置 done/串链;真 MySQL。"""
import pytest

from app.knowledge.texts import normalize_text
from app.db.models import KnowledgeChunkORM
from app.repositories.knowledge_chunks import KnowledgeChunkRepo

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield


def row(**kw) -> KnowledgeChunkORM:
    base = dict(category="退货政策", questions="邮费政策", answer="包邮说明。",
                section_path="退货政策 > 邮费政策", content_type="policy",
                is_key_clause=0, vectorize_status="pending")
    base.update(kw)
    return KnowledgeChunkORM(**base)


async def test_insert_returns_ids_and_pending(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        ids = await repo.insert_chunks([row(), row(answer="第二条。")])
        assert len(ids) == 2 and ids[0] < ids[1]
        pending = await repo.pending_batch(limit=10)
        assert [p.id for p in pending] == ids
        assert all(p.vectorize_status == "pending" and p.vector_id is None for p in pending)


async def test_triple_dedupe(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        await repo.insert_chunks([row()])
        triples = await repo.load_all_triples()
        key = (normalize_text("退货政策"), normalize_text("邮费政策"), normalize_text("包邮说明。"))
        assert key in triples


async def test_backfill_done_transactional(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        ids = await repo.insert_chunks([row(), row(answer="第二条。")])
        await repo.backfill_done([(ids[0], str(ids[0])), (ids[1], str(ids[1]))])
        got = await repo.get_by_ids(ids)
        assert all(g.vectorize_status == "done" and g.vector_id == str(g.id) for g in got)
        assert await repo.pending_batch(limit=10) == []      # done 不再被捞起


async def test_get_by_ids_preserves_given_order_and_missing_filtered(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        ids = await repo.insert_chunks([row(answer="A。"), row(answer="B。"), row(answer="C。")])
        got = await repo.get_by_ids([ids[2], ids[0], 999999])
        assert [g.id for g in got] == [ids[2], ids[0]]       # 按 given 序,缺行滤掉


async def test_link_neighbors(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        ids = await repo.insert_chunks([row(answer="一。"), row(answer="二。"), row(answer="三。")])
        await repo.link_neighbors(ids)
        got = await repo.get_by_ids(ids)
        assert got[0].prev_chunk_id is None and got[0].next_chunk_id == ids[1]
        assert got[1].prev_chunk_id == ids[0] and got[1].next_chunk_id == ids[2]
        assert got[2].prev_chunk_id == ids[1] and got[2].next_chunk_id is None


async def test_delete_all_for_rebuild(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        ids = await repo.insert_chunks([row(), row(answer="二。")])
        await repo.link_neighbors(ids)
        await repo.delete_all()
        assert await repo.pending_batch(limit=10) == []
```

- [ ] **Step 3: 跑测试确认失败**

Run: `uv run pytest tests/test_knowledge_chunks_repo.py -q`
Expected: FAIL 或 skip(模块不存在;MySQL 在跑则 FAIL no module)

- [ ] **Step 4: 实现 `app/repositories/knowledge_chunks.py`**

```python
# app/repositories/knowledge_chunks.py
"""knowledge_chunks 仓:权威源侧数据语义。只说 SQL 不说业务。"""
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import KnowledgeChunkORM
from app.knowledge.texts import normalize_text

__all__ = ["KnowledgeChunkRepo"]


class KnowledgeChunkRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def insert_chunks(self, rows: list[KnowledgeChunkORM]) -> list[int]:
        """批量插入(调用方保证已过三元组查重);返回与顺序一致的 id 列表。"""
        if not rows:
            return []
        self.session.add_all(rows)
        await self.session.flush()          # 拿 id,事务提交权留给调用方
        await self.session.commit()
        return [r.id for r in rows]

    async def load_all_triples(self) -> set[tuple[str, str, str]]:
        """全表归一化三元组,内存比对(演示库规模几十~几百行,不写 SQL 端归一化)。"""
        result = await self.session.execute(select(KnowledgeChunkORM))
        return {
            (normalize_text(r.category), normalize_text(r.questions), normalize_text(r.answer))
            for r in result.scalars().all()
        }

    async def pending_batch(self, limit: int) -> list[KnowledgeChunkORM]:
        result = await self.session.execute(
            select(KnowledgeChunkORM)
            .where(KnowledgeChunkORM.vectorize_status == "pending")
            .order_by(KnowledgeChunkORM.id.asc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def backfill_done(self, id_vector_pairs: list[tuple[int, str]]) -> None:
        """回填 vector_id 并置 done——单事务;done 蕴含 Milvus 已写入(调用方保证顺序)。"""
        for chunk_id, vector_id in id_vector_pairs:
            await self.session.execute(
                update(KnowledgeChunkORM)
                .where(KnowledgeChunkORM.id == chunk_id, KnowledgeChunkORM.vectorize_status == "pending")
                .values(vector_id=vector_id, vectorize_status="done")
            )
        await self.session.commit()

    async def get_by_ids(self, ids: list[int]) -> list[KnowledgeChunkORM]:
        """按给定顺序返回存在的行,缺行滤掉(在线回查序 = Milvus 相似度序)。"""
        if not ids:
            return []
        result = await self.session.execute(
            select(KnowledgeChunkORM).where(KnowledgeChunkORM.id.in_(ids))
        )
        found = {r.id: r for r in result.scalars().all()}
        return [found[i] for i in ids if i in found]

    async def load_all_questions_lines(self) -> set[str]:
        """全部已存行的 questions 按行拆分的归一化问法集合(挖矿去重匹配目标,spec §6.4)。"""
        result = await self.session.execute(select(KnowledgeChunkORM.questions))
        from app.knowledge.texts import split_questions
        return {
            normalize_text(q) for (questions,) in result.all() for q in split_questions(questions)
        }

    async def link_neighbors(self, ordered_ids: list[int]) -> None:
        """同一文档内按产出顺序串 prev/next(逐对 UPDATE,演示库规模可接受)。"""
        for left, right in zip(ordered_ids, ordered_ids[1:]):
            await self.session.execute(
                update(KnowledgeChunkORM).where(KnowledgeChunkORM.id == left).values(next_chunk_id=right)
            )
            await self.session.execute(
                update(KnowledgeChunkORM).where(KnowledgeChunkORM.id == right).values(prev_chunk_id=left)
            )
        await self.session.commit()

    async def delete_all(self) -> None:
        """--rebuild 用:DELETE 清空(TRUNCATE 会撞 prev/next 自引用外键)。"""
        await self.session.execute(delete(KnowledgeChunkORM))
        await self.session.commit()
```

- [ ] **Step 5: 跑测试确认通过**

Run: `uv run pytest tests/test_knowledge_chunks_repo.py -q`
Expected: PASS(6 passed;MySQL 未启动则 skip)

- [ ] **Step 6: dev-notes 追记 + commit**

```bash
git add -A && git commit -m "feat(ch03): knowledge_chunks 仓——三元组查重/捞pending/事务回填/串链/DELETE清库 + 测试表隔离fixture

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 6: QaStagingRepo(挖矿中转侧)

**Files:**
- Create: `app/repositories/qa_staging.py`
- Test: `tests/test_qa_staging_repo.py`(集成)

- [ ] **Step 1: 写失败测试**

```python
# tests/test_qa_staging_repo.py
"""qa_extraction_staging 仓:批量插/拉 extracted/置 kept discarded/清空。"""
import pytest

from app.repositories.qa_staging import QaStagingRepo

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield


async def test_insert_fetch_mark_flow(session_factory):
    async with session_factory() as s:
        repo = QaStagingRepo(s)
        await repo.insert_extracted("b1", "conv-1", [("会员积分怎么攒?", "消费1元积1分。")])
        await repo.insert_extracted("b1", "conv-2", [("改收货地址", "已改。"), ("今天天气好", "哈哈")])
        rows = await repo.fetch_extracted()
        assert len(rows) == 3 and all(r.status == "extracted" for r in rows)
        assert {r.batch_no for r in rows} == {"b1"}

        keep_ids = [r.id for r in rows if "积分" in r.question]
        drop_ids = [r.id for r in rows if r.id not in keep_ids]
        await repo.mark(keep_ids, "kept")
        await repo.mark(drop_ids, "discarded")
        assert await repo.fetch_extracted() == []
        kept = await repo.fetch_by_status("kept")
        assert len(kept) == 1 and "积分" in kept[0].question


async def test_clear(session_factory):
    async with session_factory() as s:
        repo = QaStagingRepo(s)
        await repo.insert_extracted("b2", "c1", [("q", "a")])
        await repo.clear()
        assert await repo.fetch_by_status("kept") == []
        assert await repo.fetch_extracted() == []
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_qa_staging_repo.py -q`
Expected: FAIL

- [ ] **Step 3: 实现 `app/repositories/qa_staging.py`**

```python
# app/repositories/qa_staging.py
"""qa_extraction_staging 仓:分批抽取的中转暂存。"""
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import QaStagingORM

__all__ = ["QaStagingRepo"]


class QaStagingRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def insert_extracted(self, batch_no: str, source_ref: str, pairs: list[tuple[str, str]]) -> int:
        """一批问答对入暂存(extracted);返回写入条数。"""
        self.session.add_all([
            QaStagingORM(batch_no=batch_no, source_ref=source_ref, question=q, answer=a)
            for q, a in pairs
        ])
        await self.session.commit()
        return len(pairs)

    async def fetch_extracted(self) -> list[QaStagingORM]:
        result = await self.session.execute(
            select(QaStagingORM).where(QaStagingORM.status == "extracted").order_by(QaStagingORM.id.asc())
        )
        return list(result.scalars().all())

    async def fetch_by_status(self, status: str) -> list[QaStagingORM]:
        result = await self.session.execute(
            select(QaStagingORM).where(QaStagingORM.status == status).order_by(QaStagingORM.id.asc())
        )
        return list(result.scalars().all())

    async def mark(self, ids: list[int], status: str) -> None:
        if not ids:
            return
        await self.session.execute(
            update(QaStagingORM).where(QaStagingORM.id.in_(ids)).values(status=status)
        )
        await self.session.commit()

    async def clear(self) -> None:
        await self.session.execute(delete(QaStagingORM))
        await self.session.commit()
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_qa_staging_repo.py -q`
Expected: PASS

- [ ] **Step 5: dev-notes 追记 + commit**

```bash
git add -A && git commit -m "feat(ch03): qa_extraction_staging 仓——批量入暂存/状态流转/清空

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 7: embeddings.py——SiliconFlow 嵌入封装(含坏向量校验)

**Files:**
- Create: `app/knowledge/embeddings.py`
- Test: `tests/test_knowledge_embeddings.py`(单测,fake,不出网)

- [ ] **Step 1: 写失败测试**

```python
# tests/test_knowledge_embeddings.py
"""嵌入封装:构造参数指向 SiliconFlow;批量嵌入带 1024 维/非空校验(用 fake 不出网)。"""
import pytest

from app.core.config import Settings
from app.knowledge.embeddings import EmbeddingInvalidError, embed_texts, get_embedder


def _settings_kwargs(**over):
    """封闭 Settings(仿 tests/test_config.py 的 _base_kwargs):_env_file=None 屏蔽 .env。
    embed_api_key 必须非空——langchain-openai 1.6 对空 key 在构造时就抛 OpenAIError。"""
    kwargs = {
        "_env_file": None,
        "llm_base_url": "https://x",
        "llm_api_key": "k",
        "llm_model": "m",
        "embed_api_key": "sk-test",
    }
    kwargs.update(over)
    return kwargs


def test_get_embedder_points_to_siliconflow():
    emb = get_embedder(Settings(**_settings_kwargs()))
    assert emb.model == "BAAI/bge-m3"                  # 默认模型
    assert emb.check_embedding_ctx_length is False     # 第三方兼容端点跳过 tiktoken 切分


class FakeEmbedder:
    def __init__(self, vectors):
        self._vectors = vectors

    async def aembed_documents(self, texts):
        return self._vectors


async def test_embed_texts_passes_valid():
    vecs = await embed_texts(FakeEmbedder([[0.1] * 1024, [0.2] * 1024]), ["a", "b"], dim=1024)
    assert len(vecs) == 2 and len(vecs[0]) == 1024


async def test_embed_texts_rejects_wrong_dim():
    with pytest.raises(EmbeddingInvalidError):
        await embed_texts(FakeEmbedder([[0.1] * 512]), ["a"], dim=1024)


async def test_embed_texts_rejects_empty_vector():
    with pytest.raises(EmbeddingInvalidError):
        await embed_texts(FakeEmbedder([[]]), ["a"], dim=1024)


async def test_embed_texts_rejects_count_mismatch():
    with pytest.raises(EmbeddingInvalidError):
        await embed_texts(FakeEmbedder([[0.1] * 1024]), ["a", "b"], dim=1024)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_knowledge_embeddings.py -q`
Expected: FAIL(No module named)

- [ ] **Step 3: 实现 `app/knowledge/embeddings.py`**

```python
# app/knowledge/embeddings.py
"""嵌入模型唯一构造处(spec 对标 core/llm.py 的地位)。

SiliconFlow OpenAI 兼容 /embeddings + BAAI/bge-m3(固定 1024 维)。
已知坑:该服务偶发 HTTP 200 但返回空/非法向量(第三方集成报告)——
embed_texts 统一校验维度与非空,坏向量抛 EmbeddingInvalidError 让调用方当批失败走重跑闭环。
check_embedding_ctx_length=False:第三方端点别走 tiktoken 预切分。
"""
from langchain_openai import OpenAIEmbeddings

from app.core.config import Settings

__all__ = ["EmbeddingInvalidError", "embed_texts", "get_embedder"]


class EmbeddingInvalidError(RuntimeError):
    """上游返回的向量缺维/为空/条数不齐,当批失败。"""


def get_embedder(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embed_model,
        api_key=settings.embed_api_key,
        base_url=settings.embed_base_url,
        check_embedding_ctx_length=False,
    )


async def embed_texts(embedder, texts: list[str], dim: int) -> list[list[float]]:
    vectors = await embedder.aembed_documents(list(texts))
    if len(vectors) != len(texts):
        raise EmbeddingInvalidError(f"向量条数不齐: 请求 {len(texts)} 得 {len(vectors)}")
    for i, v in enumerate(vectors):
        if not v or len(v) != dim:
            raise EmbeddingInvalidError(f"第 {i} 条向量非法: 维度 {len(v) if v else 0} != {dim}")
    return vectors


async def embed_query(embedder, text: str, dim: int) -> list[float]:
    return (await embed_texts(embedder, [text], dim))[0]
```

(`embed_query` 也导出;测试文件相应补一条 `test_embed_query_single`。)

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_knowledge_embeddings.py -q`
Expected: PASS

- [ ] **Step 5: dev-notes 追记 + commit**

```bash
git add -A && git commit -m "feat(ch03): SiliconFlow 嵌入封装——唯一构造处 + 1024维/非空校验(坏向量当批失败)

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 8: milvus_store.py + conftest 探活 fixture

**Files:**
- Create: `app/knowledge/milvus_store.py`
- Modify: `tests/conftest.py`(追加 `milvus_client` fixture)
- Test: `tests/test_milvus_store.py`(集成,真 Milvus)

- [ ] **Step 1: conftest 追加 fixture**

`tests/conftest.py` 末尾追加:

```python
def milvus_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 19530), timeout=0.5):
            return True
    except OSError:
        return False


@pytest.fixture
async def milvus_client():
    """真 Milvus 探活 fixture;集合名随机,测试结束 drop 并关连接,互不污染。"""
    if not milvus_up():
        pytest.skip("Milvus(127.0.0.1:19530)未启动:先 docker compose up -d")
    import uuid

    from pymilvus import AsyncMilvusClient

    client = AsyncMilvusClient("http://127.0.0.1:19530")
    collection = f"t_{uuid.uuid4().hex[:12]}"
    yield client, collection
    if await client.has_collection(collection):
        await client.drop_collection(collection)
    await client.close()
```

- [ ] **Step 2: 写失败测试**

```python
# tests/test_milvus_store.py
"""Milvus 集合封装:自动建集合/upsert 幂等(同 pk 覆盖不重复)/search 保序/清理。"""
import pytest

from app.knowledge.milvus_store import KnowledgeVectorStore

pytestmark = pytest.mark.integration

DIM = 8  # 测试用小维度,集合封装与维度无关


@pytest.fixture
async def store(milvus_client):
    client, collection = milvus_client
    s = KnowledgeVectorStore(client, collection, dim=DIM)
    await s.ensure_collection()
    return s


def vec(seed: float) -> list[float]:
    return [seed] * DIM


async def test_ensure_collection_idempotent(store):
    await store.ensure_collection()          # 再来一次不炸
    assert await store.count() == 0


async def test_upsert_overwrites_same_pk(store):
    await store.upsert([1], [vec(0.9)])
    await store.upsert([1], [vec(0.1)])      # 同 pk 重插:覆盖,不产生重复行
    assert await store.count() == 1
    hits = await store.search_ids(vec(0.1), top_k=3)
    assert hits == [1]


async def test_search_returns_ranked_ids(store):
    await store.upsert([1, 2, 3], [vec(0.1), vec(0.9), vec(0.5)])
    hits = await store.search_ids(vec(0.9), top_k=2)
    assert hits[0] == 2                      # 最相似排前
    assert len(hits) == 2


async def test_search_empty_collection(store):
    assert await store.search_ids(vec(0.5), top_k=3) == []


async def test_drop(store, milvus_client):
    client, collection = milvus_client
    await store.drop()
    assert not await client.has_collection(collection)
```

- [ ] **Step 3: 跑测试确认失败**

Run: `uv run pytest tests/test_milvus_store.py -q`
Expected: FAIL 或 skip

- [ ] **Step 4: 实现 `app/knowledge/milvus_store.py`**

```python
# app/knowledge/milvus_store.py
"""Milvus 集合封装:极简 schema {id INT64 pk, vector FLOAT_VECTOR}——只懂向量不懂业务。

关键约定:写路径一律 upsert(官方文档:insert 不查重 pk 会产生重复行,覆盖语义必须 upsert);
检索只拿 id 列表,原文回查 MySQL(spec §2 方案 A,权威源落地)。
"""
from pymilvus import AsyncMilvusClient

__all__ = ["KnowledgeVectorStore"]


class KnowledgeVectorStore:
    def __init__(self, client: AsyncMilvusClient, collection: str, dim: int) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim

    async def ensure_collection(self) -> None:
        if not await self.client.has_collection(self.collection):
            # 快速路径: pk "id" + FLOAT_VECTOR "vector",COSINE,显式 id(非 auto_id)
            await self.client.create_collection(
                self.collection,
                dimension=self.dim,
                primary_field_name="id",
                id_type="int",
                vector_field_name="vector",
                metric_type="COSINE",
                auto_id=False,
            )

    async def upsert(self, ids: list[int], vectors: list[list[float]]) -> None:
        if not ids:
            return
        await self.client.upsert(self.collection, data=[
            {"id": i, "vector": v} for i, v in zip(ids, vectors)
        ])

    async def search_ids(self, vector: list[float], top_k: int) -> list[int]:
        results = await self.client.search(self.collection, data=[vector], limit=top_k)
        return [int(hit["id"]) for hit in results[0]] if results else []

    async def count(self) -> int:
        rows = await self.client.query(self.collection, filter="id >= 0", output_fields=["id"])
        return len(rows)

    async def drop(self) -> None:
        if await self.client.has_collection(self.collection):
            await self.client.drop_collection(self.collection)
```

- [ ] **Step 5: 跑测试确认通过**

Run: `uv run pytest tests/test_milvus_store.py -q`
Expected: PASS(5 passed;Milvus 未启动则 skip)

- [ ] **Step 6: dev-notes 追记 + commit**

```bash
git add -A && git commit -m "feat(ch03): Milvus 集合封装——极简schema/upsert幂等/search保序 + conftest 探活

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 9: 样例知识文档 + Phase B 共享向量化模块

**Files:**
- Create: `data/knowledge/退货政策.md`、`data/knowledge/商品FAQ.md`、`data/knowledge/售后手册.md`
- Create: `app/jobs/__init__.py`、`app/jobs/vectorize.py`
- Test: `tests/test_vectorize_job.py`(集成;embed 用 fake,不出网)

样例文档是**数据类产出**:内容正确性由 T13 检索评估验证,本任务只保证文件存在、可解析、含验收 1 靶子(运费/邮费政策)。

- [ ] **Step 1: 写三份样例文档**

`data/knowledge/退货政策.md`(政策类,questions=章节标题;**「邮费政策」节是验收 1 的召回靶子,措辞刻意与「邮费是多少」不同说法**):

```markdown
# 退货政策

## 退货总则

商品自签收之日起 7 天内,在不影响二次销售的前提下可申请无理由退货。质量问题退货时限放宽至签收后 15 天。定制类、贴身衣物及鲜活易腐商品不支持无理由退货。

## 邮费政策

平台对订单运费的收取规则如下。满足包邮门槛的订单免收运费。

| 订单类型 | 运费规则 |
| --- | --- |
| 普通订单 | 单笔实付满 99 元包邮,未满收取 8 元运费 |
| 生鲜订单 | 单笔实付满 199 元包邮,未满收取 12 元运费 |
| 偏远地区 | 在上述基础上加收 5 元附加运费 |

退货邮寄费用的承担:质量问题或发错货的退货,来回运费由商家承担;无理由退货的寄回运费由买家自行承担,运费险可在签收后自动理赔。

## 退货流程

第一步,在订单详情页发起退货申请并选择原因。第二步,审核通过后按页面提示寄回商品并填写物流单号。第三步,仓库验收合格后,退款将在 3 个工作日内原路退回。
```

`data/knowledge/商品FAQ.md`(FAQ 类,`###` 即真实问法):

```markdown
# 商品FAQ

## 退换货

### 邮费是多少?

国内大部分地区包邮,偏远地区加收附加运费;具体金额以结算页展示为准。

### 七天无理由退货要满足什么条件?

商品需保持原包装、配件与赠品齐全,不影响二次销售;签收后 7 天内发起申请。

### 怎么开发票?

下单时在备注填写发票抬头,支持电子普通发票,发货后 7 个工作日内开出。

## 发货

### 多久发货?

现货商品 48 小时内发出,预售商品按页面标注时间发货。

### 可以指定快递吗?

目前不支持指定快递,系统按收货地址自动分配最优物流。
```

`data/knowledge/售后手册.md`(手册类,含超长表格触发表格切分规则):

```markdown
# 售后手册

## 售后分级

一级售后由智能客服直接处理,覆盖查询类与政策咨询类诉求。二级售后转人工坐席,覆盖投诉、赔付与超出售后范围的诉求。三级售后升级专员,处理重大投诉与监管介入事件。

## 赔付标准

| 场景 | 赔付方式 | 时限 |
| --- | --- | --- |
| 发货超时 | 按实付金额 5% 赔付优惠券 | 发货后自动到账 |
| 物流停滞超 7 天 | 优先补发或全额退款 | 客服核实后 1 个工作日 |
| 商品破损 | 补发新品或退款 | 凭照片 24 小时内响应 |
| 缺件少件 | 48 小时内补寄 | 凭开箱视频核实 |
| 价格保护 | 差价退还 | 下单 15 天内申请 |
| 虚假宣传 | 退一赔三起步 | 专员核实后 3 个工作日 |
| 质量问题 | 退货退款并承担运费 | 凭质检凭证受理 |
| 服务态度投诉 | 视情况赔付优惠券 | 24 小时内回电 |
```

- [ ] **Step 2: 写失败测试(Phase B 循环 + 中断续跑)**

```python
# tests/test_vectorize_job.py
"""Phase B 共享向量化循环:批处理/回填/中断续跑(embed 用 fake,不出网)。"""
import pytest

from app.db.models import KnowledgeChunkORM
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.repositories.knowledge_chunks import KnowledgeChunkRepo

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield


def fake_vec(seed: str, dim: int = 8) -> list[float]:
    h = abs(hash(seed)) % 1000
    return [(h % 97) / 97 + seed.count("a") * 0.01] * dim


class FakeEmbedder:
    """确定性 fake:同文本同向量;可注入第 N 批后抛异常模拟中断。"""

    def __init__(self, fail_after_batch: int | None = None):
        self.calls = 0
        self.fail_after_batch = fail_after_batch

    async def aembed_documents(self, texts):
        self.calls += 1
        if self.fail_after_batch is not None and self.calls > self.fail_after_batch:
            raise RuntimeError("模拟建库中断")
        return [fake_vec(t) for t in texts]


async def seed_chunks(session_factory, n=5):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        rows = [KnowledgeChunkORM(category="退货政策", questions=f"节{i}", answer=f"内容{i}。内容{i}补充。",
                                  section_path="退货政策", content_type="policy", is_key_clause=0)
                for i in range(n)]
        return await repo.insert_chunks(rows)


async def test_phase_b_completes_and_backfills(session_factory, milvus_client):
    client, collection = milvus_client
    ids = await seed_chunks(session_factory, 5)
    store = KnowledgeVectorStore(client, collection, dim=8)
    await store.ensure_collection()
    deps = VectorizeDeps(session_factory=session_factory, store=store, embedder=FakeEmbedder(),
                         dim=8, batch_size=2)
    done = await run_phase_b(deps)
    assert done == 5
    async with session_factory() as s:
        rows = await KnowledgeChunkRepo(s).get_by_ids(ids)
        assert all(r.vectorize_status == "done" and r.vector_id == str(r.id) for r in rows)
    assert await store.count() == 5


async def test_phase_b_resume_after_interruption(session_factory, milvus_client):
    """验收 2 的自动化形态:第一批成功后人为中断,重跑捡起剩余 pending,无重复向量。"""
    client, collection = milvus_client
    ids = await seed_chunks(session_factory, 5)
    store = KnowledgeVectorStore(client, collection, dim=8)
    await store.ensure_collection()
    breaker = FakeEmbedder(fail_after_batch=1)
    deps = VectorizeDeps(session_factory=session_factory, store=store, embedder=breaker,
                         dim=8, batch_size=2)
    with pytest.raises(RuntimeError, match="中断"):
        await run_phase_b(deps)
    async with session_factory() as s:
        partial = await KnowledgeChunkRepo(s).get_by_ids(ids)
        assert sum(r.vectorize_status == "done" for r in partial) == 2   # 只完成第一批

    deps2 = VectorizeDeps(session_factory=session_factory, store=store, embedder=FakeEmbedder(),
                          dim=8, batch_size=2)
    done = await run_phase_b(deps2)          # 换新 embedder 重跑:捡起剩余 3 条 pending
    assert done == 3
    assert await store.count() == 5                 # 无重复行
    async with session_factory() as s:
        rows = await KnowledgeChunkRepo(s).get_by_ids(ids)
        assert all(r.vectorize_status == "done" for r in rows)
```

(注:重跑用新 embedder 构造新 deps 即可,代码块里已写明;round-2 评审曾验证此写法。)

- [ ] **Step 3: 实现 `app/jobs/vectorize.py`**

```python
# app/jobs/vectorize.py
"""Phase B 共享循环:pending 捞批 → embed → Milvus upsert → 事务回填置 done。

幂等闭环(spec §5):批内顺序 embed → upsert → backfill;
中断后重跑,pending 捞批自动捡起,Milvus 同 pk upsert 覆盖。
坏向量(维度/非空校验不过)抛 EmbeddingInvalidError → 整个 Phase B 失败退出,重跑兜底。
"""
from dataclasses import dataclass

from app.knowledge.embeddings import embed_texts
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.texts import build_vector_text
from app.repositories.knowledge_chunks import KnowledgeChunkRepo


@dataclass
class VectorizeDeps:
    session_factory: object
    store: KnowledgeVectorStore
    embedder: object
    dim: int
    batch_size: int = 64


async def run_phase_b(deps: VectorizeDeps, progress=None) -> int:
    total = 0
    while True:
        async with deps.session_factory() as session:
            repo = KnowledgeChunkRepo(session)
            rows = await repo.pending_batch(deps.batch_size)
            if not rows:
                break
            texts = [build_vector_text(r.category, r.questions, r.answer) for r in rows]
            vectors = await embed_texts(deps.embedder, texts, deps.dim)
            await deps.store.upsert([r.id for r in rows], vectors)
            await repo.backfill_done([(r.id, str(r.id)) for r in rows])
            total += len(rows)
            if progress:
                progress(total)
    return total
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_vectorize_job.py -q`
Expected: PASS

- [ ] **Step 5: dev-notes 追记 + commit**

```bash
git add -A && git commit -m "feat(ch03): 样例知识文档三份 + Phase B 共享向量化循环(中断续跑集成测试)

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 10: build_knowledge CLI(Phase A + 调 Phase B + --rebuild)

**Files:**
- Create: `app/jobs/build_knowledge.py`
- Test: `tests/test_build_knowledge.py`(集成,fake embed)

- [ ] **Step 1: 写失败测试**

```python
# tests/test_build_knowledge.py
"""建库 Phase A:解析 data/knowledge → 三元组幂等入库 → 串链;重跑不重复。"""
from pathlib import Path

import pytest

from app.jobs import build_knowledge
from app.jobs.vectorize import VectorizeDeps
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from tests.test_vectorize_job import FakeEmbedder

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield

DATA = Path(__file__).resolve().parents[1] / "data" / "knowledge"


async def test_phase_a_parses_and_links(session_factory):
    async with session_factory() as s:
        repo = KnowledgeChunkRepo(s)
        n = await build_knowledge.phase_a(session_factory, data_dir=DATA)
        assert n > 0
        rows = await repo.pending_batch(limit=1000)
        assert any("邮费政策" == r.questions for r in rows)          # 验收 1 靶子在库
        assert any(r.content_type == "faq" for r in rows)
        linked = [r for r in rows if r.prev_chunk_id or r.next_chunk_id]
        assert linked, "同文档多块应串链"


async def test_phase_a_rerun_no_duplicates(session_factory):
    n1 = await build_knowledge.phase_a(session_factory, data_dir=DATA)
    n2 = await build_knowledge.phase_a(session_factory, data_dir=DATA)
    assert n2 == 0                                                   # 三元组查重全跳过
    async with session_factory() as s:
        rows = await KnowledgeChunkRepo(s).pending_batch(limit=1000)
        assert len(rows) == n1


async def test_full_build_end_to_end(session_factory, milvus_client):
    client, collection = milvus_client
    store = KnowledgeVectorStore(client, collection, dim=8)
    await build_knowledge.main(data_dir=DATA, rebuild=False,
                               deps_for_test=VectorizeDeps(
                                   session_factory=session_factory, store=store,
                                   embedder=FakeEmbedder(), dim=8, batch_size=4))
    assert await store.count() > 0


async def test_rebuild_clears_and_rebuilds(session_factory, milvus_client):
    client, collection = milvus_client
    store = KnowledgeVectorStore(client, collection, dim=8)
    await build_knowledge.main(data_dir=DATA, rebuild=False,
                               deps_for_test=VectorizeDeps(
                                   session_factory=session_factory, store=store,
                                   embedder=FakeEmbedder(), dim=8, batch_size=4))
    count_before = await store.count()
    await build_knowledge.main(data_dir=DATA, rebuild=True,
                               deps_for_test=VectorizeDeps(
                                   session_factory=session_factory, store=store,
                                   embedder=FakeEmbedder(), dim=8, batch_size=4))
    assert await store.count() == count_before                       # 清了重建,数量一致
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_build_knowledge.py -q`
Expected: FAIL

- [ ] **Step 3: 实现 `app/jobs/build_knowledge.py`**

```python
# app/jobs/build_knowledge.py
"""建库 CLI:uv run python -m app.jobs.build_knowledge [--rebuild]

Phase A:解析 data/knowledge/*.md → chunker → 归一化三元组查重 → 插 pending → 同文档串链
Phase B:调 vectorize.run_phase_b(可注入 deps 供测试;生产路径现场构造)
--rebuild:DELETE 清空 knowledge_chunks + drop Milvus 集合后重建(连挖矿入库 QA 一并清)。
"""
import argparse
import asyncio
import sys
from pathlib import Path

from pymilvus import AsyncMilvusClient

from app.core.config import get_settings
from app.db.engine import create_db_engine, create_session_factory
from app.db.models import KnowledgeChunkORM
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.knowledge.chunker import chunk_document
from app.knowledge.embeddings import get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.texts import is_key_clause, normalize_text
from app.repositories.knowledge_chunks import KnowledgeChunkRepo

# 文件名(去扩展名)→ content_type;未列出的默认 policy
CONTENT_TYPE_BY_NAME = {"商品FAQ": "faq", "退货政策": "policy", "售后手册": "manual"}


def content_type_for(path: Path) -> str:
    return CONTENT_TYPE_BY_NAME.get(path.stem, "policy")


async def phase_a(session_factory, data_dir: Path) -> int:
    """解析全部文档入库,返回新插入条数;重复三元组跳过(spec §5 Phase A 幂等)。"""
    inserted = 0
    for md_path in sorted(data_dir.glob("*.md")):
        chunks = chunk_document(
            md_path.read_text(encoding="utf-8"),
            content_type=content_type_for(md_path),
            max_chars=get_settings().chunk_max_chars,
            overlap_chars=get_settings().chunk_overlap_chars,
        )
        async with session_factory() as session:
            repo = KnowledgeChunkRepo(session)
            existing = await repo.load_all_triples()
            fresh = [
                c for c in chunks
                if (normalize_text(c.category), normalize_text(c.questions), normalize_text(c.answer)) not in existing
            ]
            rows = [
                KnowledgeChunkORM(
                    category=c.category, questions=c.questions, answer=c.answer,
                    section_path=c.section_path, content_type=c.content_type,
                    is_key_clause=int(c.is_key_clause), vectorize_status="pending",
                )
                for c in fresh
            ]
            ids = await repo.insert_chunks(rows)
            await repo.link_neighbors(ids)
        inserted += len(ids)
        print(f"[phase-a] {md_path.name}: 解析 {len(chunks)} 块, 新入库 {len(ids)} 块")
    return inserted


async def phase_b(session_factory, store: KnowledgeVectorStore) -> int:
    settings = get_settings()
    deps = VectorizeDeps(
        session_factory=session_factory, store=store, embedder=get_embedder(settings),
        dim=settings.embed_dim, batch_size=settings.embed_batch_size,
    )
    return await run_phase_b(deps, progress=lambda n: print(f"[phase-b] 已向量化 {n} 块"))


async def main(data_dir: Path | None = None, rebuild: bool = False, deps_for_test: VectorizeDeps | None = None) -> None:
    """deps_for_test 非空时全部走注入件(session_factory/store 都不另建),生产路径才现场构造——
    否则测试会把 8 维 fake 向量推进 1024 维生产集合、--rebuild 会误 drop 生产集合(评审修复)。"""
    settings = get_settings()
    data_dir = data_dir or Path("data/knowledge")
    if deps_for_test is not None:
        session_factory, store = deps_for_test.session_factory, deps_for_test.store
        engine = None
    else:
        engine = create_db_engine(settings)
        session_factory = create_session_factory(engine)
        store = KnowledgeVectorStore(
            AsyncMilvusClient(settings.milvus_uri), settings.milvus_collection, settings.embed_dim
        )
    try:
        if rebuild:
            async with session_factory() as session:
                await KnowledgeChunkRepo(session).delete_all()
            await store.drop()
            print("[rebuild] MySQL 知识块与 Milvus 集合已清空(挖矿入库 QA 一并清,重跑 mine_qa 可恢复)")
        await store.ensure_collection()
        n = await phase_a(session_factory, data_dir)
        if deps_for_test is not None:
            n_vec = await run_phase_b(deps_for_test)
        else:
            n_vec = await phase_b(session_factory, store)
        print(f"[done] 新入库 {n} 块, 本次向量化 {n_vec} 块")
    finally:
        if engine is not None:
            await engine.dispose()


def cli() -> None:
    parser = argparse.ArgumentParser(description="知识库建库:Markdown → MySQL pending → Milvus")
    parser.add_argument("--rebuild", action="store_true", help="清空两库全量重建")
    parser.add_argument("--data-dir", default="data/knowledge")
    args = parser.parse_args()
    try:
        asyncio.run(main(data_dir=Path(args.data_dir), rebuild=args.rebuild))
    except Exception as exc:               # CLI 边界:打日志退非零,不打断栈给排障留证据
        print(f"[fatal] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    cli()
```

(落码注意:imports 一律置顶;`deps_for_test` 分支的语义是「测试完全接管依赖」,生产分支才建 engine/store——评审修复的教训写进 docstring 了,别删。)

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_build_knowledge.py -q`
Expected: PASS(4 passed)

- [ ] **Step 5: 真跑一次冒烟(真 SiliconFlow,需 .env 已配 EMBED_API_KEY)**

```bash
uv run python -m app.jobs.build_knowledge
```

Expected: 三份文档解析日志 + `[phase-b]` 进度 + `[done]`。失败原因自查:451/401 → key 未配;连接拒绝 → Milvus 未起。

- [ ] **Step 6: dev-notes 追记 + commit**

```bash
git add -A && git commit -m "feat(ch03): build_knowledge CLI——Phase A 三元组幂等入库 + Phase B 真跑冒烟

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 11: qa_mining prompt + 抽取解析 + 标注评估

**Files:**
- Create: `app/prompts/qa_mining.py`
- Create: `app/knowledge/qa_extract.py`(LLM 调用 + JSON 解析,解析函数纯)
- Create: `evals/run_extraction_eval.py`(标注样例评估,TDD 例外)
- Test: `tests/test_qa_extract.py`(解析函数单测;LLM 调用本身走标注评估)

**TDD 例外(工作要求 1)**:prompt 与抽取质量是纯 Prompt/数据类产出,不写单测,用 `evals/run_extraction_eval.py` 标注样例评估;`parse_qa_pairs` 是纯函数,照常 TDD。

- [ ] **Step 1: 写解析函数失败测试**

```python
# tests/test_qa_extract.py
"""抽取链 JSON 解析纯函数:容忍 ```json 围栏/前后噪音/非法行。"""
import json

import pytest

from app.knowledge.qa_extract import parse_qa_pairs


def test_parse_plain_array():
    out = parse_qa_pairs('[{"question": "q1", "answer": "a1"}]')
    assert out == [{"question": "q1", "answer": "a1"}]


def test_parse_fenced_and_prose():
    text = '抽取结果如下:\n```json\n[{"question": "q", "answer": "a"}]\n```\n以上。'
    assert parse_qa_pairs(text) == [{"question": "q", "answer": "a"}]


def test_parse_drops_invalid_entries():
    text = json.dumps([
        {"question": "q1", "answer": "a1"},
        {"question": "", "answer": "a2"},          # 空问法丢弃
        {"question": "q3"},                        # 缺答案丢弃
        "不是字典",                                 # 非法行丢弃
    ], ensure_ascii=False)
    out = parse_qa_pairs(text)
    assert out == [{"question": "q1", "answer": "a1"}]


def test_parse_total_garbage_returns_empty():
    assert parse_qa_pairs("模型抽风输出") == []
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_qa_extract.py -q`
Expected: FAIL

- [ ] **Step 3: 实现 prompt 与解析**

`app/prompts/qa_mining.py`:

```python
# app/prompts/qa_mining.py
"""历史对话挖知识抽取 prompt(纯 Prompt 产出,质量验证走 evals/run_extraction_eval.py)。"""

QA_MINING_PROMPT = """你是一座电商平台的知识管理员。下面是若干段历史客服对话。
请从对话中抽取「有沉淀价值的问答对」:用户问了一个具体问题,客服给出了明确、可复用的答案。
只抽取满足以下条件的对:
- 答案包含具体规则、数字、流程或操作指引(如:积分规则、支付失败处理、运费承担)
- 问法改写成用户视角的独立问句(脱离对话也能看懂),answer 保留客服答案的完整信息
不要抽取:查订单/物流等个性化查询、闲聊寒暄、道歉安抚、没有结论的未解决问题。
只输出 JSON 数组,格式:[{{"question": "...", "answer": "..."}}],不要任何其他文字。
(注意上面花括号写成双份:本 prompt 走 .format(transcripts=...) 填充,单花括号会被当占位符炸 KeyError。)

历史对话:
{transcripts}"""
```

`app/knowledge/qa_extract.py`:

```python
# app/knowledge/qa_extract.py
"""LLM 抽取问答对:拼 prompt → 调模型 → 解析 JSON(解析为纯函数可单测)。"""
import json
import re

from langchain_core.language_models import BaseChatModel

from app.prompts.qa_mining import QA_MINING_PROMPT

__all__ = ["extract_qa_pairs", "parse_qa_pairs"]


def parse_qa_pairs(text: str) -> list[dict]:
    """容忍 ```json 围栏与前后噪音;丢非法条目(空问法/缺答案/非字典)。"""
    fenced = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    raw = fenced.group(1) if fenced else text[text.find("[") : text.rfind("]") + 1]
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return [
        {"question": str(item["question"]).strip(), "answer": str(item["answer"]).strip()}
        for item in data
        if isinstance(item, dict)
        and str(item.get("question", "")).strip()
        and str(item.get("answer", "")).strip()
    ]


async def extract_qa_pairs(llm: BaseChatModel, transcripts: str) -> list[dict]:
    response = await llm.ainvoke(QA_MINING_PROMPT.format(transcripts=transcripts))
    return parse_qa_pairs(response.text if hasattr(response, "text") else str(response.content))
```

- [ ] **Step 4: 跑解析测试确认通过**

Run: `uv run pytest tests/test_qa_extract.py -q`
Expected: PASS

- [ ] **Step 5: 写标注样例评估脚本 `evals/run_extraction_eval.py`**

```python
# evals/run_extraction_eval.py
"""ch03 挖矿抽取标注样例评估(TDD 例外:纯 Prompt 产出以标注比对验证)。

前置:.env 指向真模型。跑:env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY uv run python evals/run_extraction_eval.py
退出码:全过 0,有败 1。标注口径:must_keywords=抽出的该问法答案必须包含的关键词;must_not=这些主题不得被抽。
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.knowledge.qa_extract import extract_qa_pairs

TRANSCRIPTS = """
【对话1】用户:你们会员积分怎么算的?客服:您好,消费 1 元累计 1 积分,积分可在兑换专区换优惠券,有效期 12 个月。
【对话2】用户:我付款一直失败怎么办?客服:请先检查银行卡余额与支付限额,若用第三方支付建议更换支付方式;仍失败请提供订单号,我们人工跟进。
【对话3】用户:能便宜点吗?客服:亲,价格以页面为准,大促期间有满减活动可以关注下。
【对话4】用户:帮我查下订单到哪了。客服:好的,请提供订单号。
【对话5】用户:收货地址填错了能改吗?客服:发货前可在订单页自助修改收货地址,已发货则无法修改,可联系快递改址。
"""

# 标注:1/2/5 应抽出(关键词断言),3/4 不得产出任何对(闲聊/个性化查询)
MUST_KEYWORDS = [
    {"question_contains": "积分", "answer_contains_any": ["1 元", "1积分", "1 积分"]},
    {"question_contains": "支付失败", "answer_contains_any": ["限额", "支付方式", "余额"]},
    {"question_contains": "地址", "answer_contains_any": ["发货前", "修改"]},
]
MUST_NOT_TOPICS = ["便宜", "订单号"]        # 闲聊不抽;个性化查询不抽(抽了也算 FAIL 的主题信号)


async def main() -> int:
    llm = get_chat_model(get_settings(), temperature=0)
    pairs = await extract_qa_pairs(llm, TRANSCRIPTS)
    print(f"[抽取] 共 {len(pairs)} 对:")
    for p in pairs:
        print(f"  Q: {p['question']}\n  A: {p['answer'][:60]}")

    ok, why = True, []
    for case in MUST_KEYWORDS:
        hit = next((p for p in pairs if case["question_contains"] in p["question"]), None)
        if hit is None:
            ok = False
            why.append(f"漏抽: 应含问法「{case['question_contains']}」")
        elif not any(k in hit["answer"] for k in case["answer_contains_any"]):
            ok = False
            why.append(f"答案缺关键信息: 「{case['question_contains']}」应含 {case['answer_contains_any']}")
    blob = " ".join(p["question"] for p in pairs)
    for topic in MUST_NOT_TOPICS:
        if topic in blob:
            ok = False
            why.append(f"不该抽的主题出现: 「{topic}」(闲聊/个性化查询应过滤)")
    print(f"[{'PASS' if ok else 'FAIL'}] {'; '.join(why) or '标注比对全过'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
```

- [ ] **Step 6: 跑评估(真模型)**

```bash
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY uv run python evals/run_extraction_eval.py
```

Expected: `[PASS]`;FAIL 时按输出改 prompt 再跑(迭代上限 3 轮,仍 FAIL 停下上报)。

- [ ] **Step 7: dev-notes 追记 + commit**

```bash
git add -A && git commit -m "feat(ch03): 挖矿抽取 prompt + JSON 解析(单测)+ 标注样例评估脚本(TDD 例外)

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 12: seed_conversations + mine_qa CLI

**Files:**
- Create: `app/jobs/seed_conversations.py`
- Create: `app/jobs/mine_qa.py`
- Modify: `app/repositories/messages.py`(追加挖矿取数方法)
- Test: `tests/test_mine_qa.py`(集成;LLM 调用 monkeypatch 成 canned JSON)

- [ ] **Step 1: messages 仓追加取数方法(先写失败测试)**

`tests/test_mine_qa.py` 前半:

```python
# tests/test_mine_qa.py
"""挖矿链路:会话取数 → 分批抽取(monkeypatch LLM)→ 暂存 → 去重 → 入库 → Phase B。"""
import pytest
from sqlalchemy import select as sa_select

from app.db.models import ConversationORM, KnowledgeChunkORM, MessageORM
from app.jobs import mine_qa
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from app.repositories.qa_staging import QaStagingRepo
from tests.test_vectorize_job import FakeEmbedder

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield


async def seed_conversations(session_factory):
    async with session_factory() as s:
        c1 = ConversationORM(user_id="seed-u1")
        c2 = ConversationORM(user_id="seed-u2")
        s.add_all([c1, c2])
        await s.flush()
        s.add_all([
            MessageORM(conversation_id=c1.id, role="user", content="会员积分怎么算?"),
            MessageORM(conversation_id=c1.id, role="assistant", content="消费1元积1分,有效期12个月。"),
            MessageORM(conversation_id=c1.id, role="user", content="支付失败怎么办?"),
            MessageORM(conversation_id=c1.id, role="assistant", content="检查余额与限额,或换支付方式。"),
            MessageORM(conversation_id=c2.id, role="user", content="哈哈哈"),
            MessageORM(conversation_id=c2.id, role="assistant", content="亲,有什么可以帮您?"),
        ])
        await s.commit()
        return [c1.id, c2.id]


async def test_load_conversations_groups_pairs(session_factory):
    cids = await seed_conversations(session_factory)
    async with session_factory() as s:
        convs = await mine_qa.load_conversations(s, min_user_turns=1)
        by_id = {c["conversation_id"]: c for c in convs}
        assert cids[0] in by_id
        transcript = by_id[cids[0]]["transcript"]
        assert "用户:" in transcript and "积分" in transcript
```

(评审建议已采纳:测试块直接写干净代码,不留「落码时改」的笔误占位——该模式两轮评审里被证明易踩坑。)

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_mine_qa.py -q`
Expected: FAIL(无 load_conversations)

- [ ] **Step 3: messages 仓追加方法 + mine_qa 主体**

`app/repositories/messages.py` 的 MessageRepo 类追加:

```python
    async def load_mining_conversations(self, min_user_turns: int = 1) -> list[dict]:
        """挖矿取数:每个会话的 user/assistant 消息拼 transcript(tool 帧排除)。"""
        result = await self.session.execute(
            select(MessageORM).where(MessageORM.role.in_(("user", "assistant"))).order_by(MessageORM.id.asc())
        )
        rows = result.scalars().all()
        by_conv: dict[int, list[MessageORM]] = {}
        for r in rows:
            by_conv.setdefault(r.conversation_id, []).append(r)
        out = []
        for cid, msgs in by_conv.items():
            user_turns = sum(1 for m in msgs if m.role == "user")
            if user_turns < min_user_turns:
                continue
            transcript = "\n".join(f"{'用户' if m.role == 'user' else '客服'}:{m.content or ''}" for m in msgs)
            out.append({"conversation_id": cid, "transcript": transcript, "user_turns": user_turns})
        return out
```

`app/jobs/mine_qa.py`:

```python
# app/jobs/mine_qa.py
"""挖矿 CLI:uv run python -m app.jobs.mine_qa [--loop N] [--clean]

流程(spec §6):会话分批 → LLM 抽 QA → 暂存(extracted)→ 整体去重(kept/discarded)
→ kept 入 knowledge_chunks(pending,category=对话挖掘,content_type=mined_qa)→ Phase B。
去重两层:暂存内部互去重 + 对全部已存行 questions 逐行匹配;归一化精确比对,不做语义去重。
常驻调度交给外部 cron/任务计划程序;--loop N 为进程内简化循环。
"""
import argparse
import asyncio
import sys
import uuid
from datetime import datetime, timezone

from pymilvus import AsyncMilvusClient
from sqlalchemy import select

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.db.engine import create_db_engine, create_session_factory
from app.db.models import ConversationORM, KnowledgeChunkORM
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.knowledge.embeddings import get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.qa_extract import extract_qa_pairs
from app.knowledge.texts import is_key_clause, normalize_text
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from app.repositories.messages import MessageRepo
from app.repositories.qa_staging import QaStagingRepo

MINED_CATEGORY = "对话挖掘"
MINED_CONTENT_TYPE = "mined_qa"


async def load_conversations(session, min_user_turns: int = 1) -> list[dict]:
    return await MessageRepo(session).load_mining_conversations(min_user_turns=min_user_turns)


async def mine_once(session_factory, store: KnowledgeVectorStore, batch_sessions: int) -> dict:
    settings = get_settings()
    llm = get_chat_model(settings, temperature=0)
    async with session_factory() as s:
        convs = await load_conversations(s)
    stats = {"conversations": len(convs), "extracted": 0, "kept": 0, "discarded": 0}

    for i in range(0, len(convs), batch_sessions):
        batch = convs[i : i + batch_sessions]
        batch_no = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]
        transcripts = "\n\n".join(f"【会话{c['conversation_id']}】\n{c['transcript']}" for c in batch)
        pairs = await extract_qa_pairs(llm, transcripts)
        async with session_factory() as s:
            # extract_qa_pairs 返回 [{"question","answer"}] 字典列表,须转元组——
            # 直接把 dict 塞给 insert_extracted 会被 `for q, a in pairs` 解包成键名字符串(评审抓过)
            await QaStagingRepo(s).insert_extracted(
                batch_no, ",".join(str(c["conversation_id"]) for c in batch),
                [(p["question"], p["answer"]) for p in pairs],
            )
        stats["extracted"] += len(pairs)
        print(f"[mine] 批 {batch_no}: {len(batch)} 会话 → 抽出 {len(pairs)} 对")

    # 整体去重:暂存全部 extracted 拉平
    async with session_factory() as s:
        staging = QaStagingRepo(s)
        krepo = KnowledgeChunkRepo(s)
        rows = await staging.fetch_extracted()
        seen: set[str] = set()
        existing_q = await krepo.load_all_questions_lines()
        keep_ids, drop_ids = [], []
        for r in rows:
            key = normalize_text(r.question)
            if key in seen or key in existing_q:
                drop_ids.append(r.id)
            else:
                seen.add(key)
                keep_ids.append(r.id)
        await staging.mark(keep_ids, "kept")
        await staging.mark(drop_ids, "discarded")
        stats["kept"], stats["discarded"] = len(keep_ids), len(drop_ids)

        kept_rows = await staging.fetch_by_status("kept")
        fresh = [r for r in kept_rows if normalize_text(r.question) not in existing_q]
        if fresh:
            orms = [
                KnowledgeChunkORM(
                    category=MINED_CATEGORY, questions=r.question, answer=r.answer,
                    section_path=None, content_type=MINED_CONTENT_TYPE,
                    is_key_clause=int(is_key_clause(r.answer)), vectorize_status="pending",
                )
                for r in fresh
            ]
            ids = await KnowledgeChunkRepo(s).insert_chunks(orms)
            stats["inserted"] = len(ids)

    # Phase B(与建库共享)
    deps = VectorizeDeps(session_factory=session_factory, store=store, embedder=get_embedder(settings),
                         dim=settings.embed_dim, batch_size=settings.embed_batch_size)
    stats["vectorized"] = await run_phase_b(deps)
    return stats


async def main(loop_minutes: int | None = None, clean: bool = False) -> None:
    settings = get_settings()
    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)
    store = KnowledgeVectorStore(
        AsyncMilvusClient(settings.milvus_uri), settings.milvus_collection, settings.embed_dim
    )
    try:
        await store.ensure_collection()
        while True:
            stats = await mine_once(session_factory, store, settings.mine_batch_sessions)
            print(f"[done] {stats}")
            if clean:
                async with session_factory() as s:
                    await QaStagingRepo(s).clear()
                print("[clean] 暂存表已清空")
            if loop_minutes is None:
                break
            await asyncio.sleep(loop_minutes * 60)
    finally:
        await engine.dispose()


def cli() -> None:
    parser = argparse.ArgumentParser(description="历史对话挖知识 → 暂存 → 去重 → 入库 → 向量化")
    parser.add_argument("--loop", type=int, default=None, metavar="N", help="循环间隔分钟数(缺省跑一轮退出)")
    parser.add_argument("--clean", action="store_true", help="完成后清空暂存表")
    args = parser.parse_args()
    try:
        asyncio.run(main(loop_minutes=args.loop, clean=args.clean))
    except Exception as exc:
        print(f"[fatal] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    cli()
```

(落码注意:unused imports 清干净。)

- [ ] **Step 4: 补完集成测试(monkeypatch LLM)**

`tests/test_mine_qa.py` 追加:

```python
async def test_mine_once_dedup_and_vectorize(session_factory, milvus_client, monkeypatch):
    """canned JSON 顶替 LLM:两条独立 + 一条重复 + 一条与文档 chunk questions 撞车。"""
    client, collection = milvus_client
    await seed_conversations(session_factory)          # 别忘了 await(评审抓过这个)
    # 先给知识库塞一条文档 chunk(questions 含「邮费是多少?」),验证跨表去重
    async with session_factory() as s:
        await KnowledgeChunkRepo(s).insert_chunks([
            KnowledgeChunkORM(category="商品FAQ", questions="邮费是多少?\n七天无理由退货要满足什么条件?",
                              answer="包邮。", content_type="faq", is_key_clause=0)
        ])

    canned = (
        '[{"question": "会员积分怎么算?", "answer": "消费1元积1分。"},'
        ' {"question": "支付失败怎么办?", "answer": "换支付方式。"},'
        ' {"question": "会员积分怎么算?", "answer": "重复问法。"},'
        ' {"question": "邮费是多少?", "answer": "与文档撞车,应被丢弃。"}]'
    )

    class FakeLLM:
        async def ainvoke(self, prompt):
            class R:
                text = canned
            return R()

    monkeypatch.setattr(mine_qa, "get_chat_model", lambda settings, temperature=None: FakeLLM())
    store = KnowledgeVectorStore(client, collection, dim=8)
    await store.ensure_collection()
    monkeypatch.setattr(mine_qa, "get_embedder", lambda settings: FakeEmbedder())
    # dim=8 处理:mine_once 内部用 settings.embed_dim(1024)构造 Phase B deps,与 8 维 fake 不匹配;
    # 对策——包装 mine_qa.run_phase_b(调用点查找,须在 mine_once 之前 patch):换入 8 维 deps 后调真实现
    called = {}

    async def fake_phase_b(deps, progress=None):
        called["n"] = called.get("n", 0) + 1
        deps2 = VectorizeDeps(session_factory=deps.session_factory, store=deps.store,
                              embedder=FakeEmbedder(), dim=8, batch_size=deps.batch_size)
        return await run_phase_b(deps2, progress)

    monkeypatch.setattr(mine_qa, "run_phase_b", fake_phase_b)

    stats = await mine_qa.mine_once(session_factory, store, batch_sessions=10)
    assert stats["extracted"] == 4
    assert stats["kept"] == 2 and stats["discarded"] == 2       # 暂存内重复 1 + 撞文档 1
    assert stats["inserted"] == 2
    async with session_factory() as s:
        # mine_once 已把 Phase B 跑完,此刻应查 done 行而非 pending(pending_batch 必为空)
        mined = (await s.execute(
            sa_select(KnowledgeChunkORM).where(KnowledgeChunkORM.content_type == "mined_qa")
        )).scalars().all()
        assert len(mined) == 2
        assert all(r.category == "对话挖掘" and r.vectorize_status == "done" for r in mined)
    assert called["n"] == 1
```

(评审已按本块代码实测整条 mine_once 流程:canned JSON 下 extracted=4 / kept=2 / discarded=2 / inserted=2、Phase B 调一次、入库行 category=对话挖掘 / content_type=mined_qa / done / vector_id=str(id)。)

- [ ] **Step 5: 跑测试确认通过**

Run: `uv run pytest tests/test_mine_qa.py -q`
Expected: PASS

- [ ] **Step 6: 冒烟(真模型 + 真 Milvus + 真 SiliconFlow)**

```bash
uv run python -m app.jobs.seed_conversations
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY uv run python -m app.jobs.mine_qa
```

seed_conversations 实现:向 conversations/messages 表插 5-6 段模拟对话(仿 Task 11 TRANSCRIPTS 但扩为多轮,主题:会员积分、支付失败、改地址、发票抬头、退货运费谁出——**刻意含文档没有的主题**,展示挖矿增量价值)。幂等机制:固定 `user_id` 前缀 `seed-`,先删 `user_id LIKE 'seed-%'` 的会话及其 messages 再插(先查 conversations 拿 id 删 messages,再删会话),插完打印会话 id。

- [ ] **Step 7: dev-notes 追记 + commit**

```bash
git add -A && git commit -m "feat(ch03): mine_qa 挖矿 CLI——分批抽取/暂存/两层去重/共享PhaseB + seed_conversations

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 13: query_faq 重写(契约不变)+ 接线

**Files:**
- Modify: `app/tools/knowledge.py`(内部重写)
- Modify: `app/tools/__init__.py`(build_tools 传 settings)
- Test: `tests/test_tools_knowledge.py`(单测 fake 注入)+ `tests/test_knowledge_tool_integration.py`(集成 fake embed + 真 MySQL/Milvus)

**契约锁定(不变项):** 入参 `keyword: str`;出参 `{"results": [{"question", "answer", "category"}]}`;未命中 `{"results": [], "hint": "未命中,请按平台一般规则回答并说明仅供参考"}`。**变化项(已批准):** docstring 描述放宽;实现从 LIKE 换向量。空结果只可能来自「零召回或回查不到行」;Milvus/embed 异常直接抛,由 ToolRegistry 兜底(内部不 try/except 吞)。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_tools_knowledge.py
"""query_faq 重写:契约不变(入参/出参 shape),向量检索内部,fake 注入不出网。

注入面(与 Step 3 实现对齐):make_query_faq(session_factory, settings, *, embedder=..., store=...);
MySQL 回查通过 monkeypatch app.tools.knowledge.KnowledgeChunkRepo 顶替,不起真连接。
"""
import json

import pytest

import app.tools.knowledge as knowledge_mod
from app.core.config import Settings
from app.tools.knowledge import make_query_faq


def _stub_settings(**over):
    kwargs = {"_env_file": None, "llm_base_url": "https://x", "llm_api_key": "k", "llm_model": "m",
              "embed_api_key": "sk-test", "embed_dim": 8, "faq_top_k": 3}
    kwargs.update(over)
    return Settings(**kwargs)


class FakeEmbedder:
    async def aembed_documents(self, texts):
        return [[0.5] * 8 for _ in texts]


class FakeStore:
    def __init__(self, ids):
        self._ids = ids

    async def search_ids(self, vector, top_k):
        return self._ids[:top_k]


class FakeSessionFactory:
    def __call__(self):
        return self          # 工具体走 `async with session_factory() as ...`,工厂必须可调用

    async def __aenter__(self):
        return object()      # session 占位:Repo 已被 monkeypatch,不真正用

    async def __aexit__(self, *exc):
        return False


class FakeRepoRow:
    def __init__(self, id, question, answer, category):
        self.id, self.questions, self.answer, self.category = id, question, answer, category


def _patch_repo(monkeypatch, rows_by_id):
    class FakeRepo:
        def __init__(self, session):
            pass

        async def get_by_ids(self, ids):
            return [rows_by_id[i] for i in ids if i in rows_by_id]   # 按 given 序,缺行滤掉

    monkeypatch.setattr(knowledge_mod, "KnowledgeChunkRepo", FakeRepo)


async def test_contract_shape_preserved(monkeypatch):
    rows = {
        7: FakeRepoRow(7, "邮费是多少?\n七天无理由退货要满足什么条件?", "满99包邮。", "商品FAQ > 退换货"),
        3: FakeRepoRow(3, "怎么开发票?", "备注抬头。", "商品FAQ > 退换货"),
    }
    _patch_repo(monkeypatch, rows)
    tool = make_query_faq(
        FakeSessionFactory(), _stub_settings(),
        embedder=FakeEmbedder(), store=FakeStore([7, 3, 999]),   # 999 不在 MySQL:应滤掉
    )
    out = json.loads(await tool.ainvoke({"keyword": "邮费多少钱"}))
    assert set(out) == {"results"}                               # 出参 shape 不变
    assert [r["question"] for r in out["results"]] == ["邮费是多少?\n七天无理由退货要满足什么条件?", "怎么开发票?"]
    assert set(out["results"][0]) == {"question", "answer", "category"}
    assert out["results"][0]["category"] == "商品FAQ > 退换货"


async def test_zero_hit_returns_hint(monkeypatch):
    _patch_repo(monkeypatch, {})
    tool = make_query_faq(FakeSessionFactory(), _stub_settings(), embedder=FakeEmbedder(), store=FakeStore([]))
    out = json.loads(await tool.ainvoke({"keyword": "外星商品怎么退"}))
    assert out == {"results": [], "hint": "未命中,请按平台一般规则回答并说明仅供参考"}
```

(注入的 settings 用 `embed_dim=8` 的封闭 stub——真实 `get_settings()` 是 1024 维,配 8 维 fake embedder 会在校验处炸,评审抓过这个坑。)

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_tools_knowledge.py -q`
Expected: FAIL(`app.tools.knowledge` 还是旧实现,没有可注入的 make_query_faq 新签名/懒构造行为)

- [ ] **Step 3: 实现**

`app/tools/knowledge.py` 重写:

```python
# app/tools/knowledge.py
"""FAQ 检索工具(ch03 重写):问句向量化 → Milvus Top-K → MySQL 回查拼出参。

契约不变:入参 keyword:str,出参 {"results":[{question,answer,category}]} / 空结果带 hint。
变化:LIKE 查表 → dense 向量语义检索;docstring 放宽为问题原话(spec §9 决策)。
异常不吞:Milvus/embed 失败直接抛,由 ToolRegistry 兜成错误 JSON(spec §8)。
embedder/store 懒构造(首调才建,闭包缓存):装配期(build_tools)不依赖 EMBED_API_KEY/
Milvus 在线——缺 key 的失败发生在调用时,走 ToolRegistry 兜底而非工具装配炸(评审修复)。
"""
import json

from langchain_core.tools import tool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.knowledge.embeddings import embed_query, get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.repositories.knowledge_chunks import KnowledgeChunkRepo

_HINT = "未命中,请按平台一般规则回答并说明仅供参考"


def make_query_faq(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings | None = None,
    *,
    embedder=None,
    store: KnowledgeVectorStore | None = None,
):
    """生产路径 embedder/store 缺省懒构造(首调缓存);测试注入 fake(embedder/store/settings)。"""
    settings = settings or get_settings()
    state: dict = {"embedder": embedder, "store": store}

    def _real_deps():
        if state["embedder"] is None:
            state["embedder"] = get_embedder(settings)
        if state["store"] is None:
            from pymilvus import AsyncMilvusClient
            state["store"] = KnowledgeVectorStore(
                AsyncMilvusClient(settings.milvus_uri), settings.milvus_collection, settings.embed_dim
            )
        return state["embedder"], state["store"]

    @tool
    async def query_faq(keyword: str) -> str:
        """语义检索平台知识库(常见问题、政策、售后规则)。用户问退换货、发货、发票、邮费等政策类问题时必须先调用。
        Args:
          keyword: 用户问题原话或核心语义,不限字数,如「邮费是多少」「退货要满足什么条件」
        """
        embedder_, store_ = _real_deps()
        vector = await embed_query(embedder_, keyword, settings.embed_dim)
        ids = await store_.search_ids(vector, settings.faq_top_k)
        async with session_factory() as session:
            rows = await KnowledgeChunkRepo(session).get_by_ids(ids)   # 按 Milvus 序回查;缺行滤掉
        if not rows:
            return json.dumps({"results": [], "hint": _HINT}, ensure_ascii=False)
        return json.dumps({"results": [
            {"question": r.questions, "answer": r.answer, "category": r.category} for r in rows
        ]}, ensure_ascii=False)

    return query_faq
```

`app/tools/__init__.py`:`make_query_faq(session_factory)` 调用改 `make_query_faq(session_factory, get_settings())`(顶部 import 补 `from app.core.config import get_settings`;懒构造保证现有 `test_app_assembly.py` 装配测试不因缺 EMBED_API_KEY 变红)。

- [ ] **Step 4: 跑测试确认通过 + 回归**

```bash
uv run pytest tests/test_tools_knowledge.py tests/test_tool_registry.py tests/test_prompts.py -q
uv run pytest -q
```

Expected: 全绿(契约测试 + ch02 回归)。评审已核实 `tests/test_prompts.py` 不断言 query_faq docstring 文案,docstring 放宽不会打破现有用例。

- [ ] **Step 5: 集成测试(真 MySQL + 真 Milvus,fake embed)**

`tests/test_knowledge_tool_integration.py`:

```python
# tests/test_knowledge_tool_integration.py
"""在线链路集成:种子数据进 MySQL+Milvus(fake 向量)→ query_faq 真回查拼装。"""
import json

import pytest

from app.core.config import Settings
from app.db.models import KnowledgeChunkORM
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from app.tools.knowledge import make_query_faq

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield


def _stub_settings():
    """embed_dim 必须 =8 与 fake 向量/store 对齐;真实 get_settings() 的 1024 会让校验炸(评审缺陷5)。"""
    return Settings(_env_file=None, llm_base_url="https://x", llm_api_key="k", llm_model="m",
                    embed_api_key="sk-test", embed_dim=8, faq_top_k=3)


async def test_query_faq_end_to_end(session_factory, milvus_client):
    client, collection = milvus_client
    settings = _stub_settings()
    store = KnowledgeVectorStore(client, collection, dim=8)
    await store.ensure_collection()
    async with session_factory() as s:
        ids = await KnowledgeChunkRepo(s).insert_chunks([
            KnowledgeChunkORM(category="退货政策", questions="邮费政策", answer="满99包邮,未满8元。",
                              content_type="policy", is_key_clause=0),
            KnowledgeChunkORM(category="商品FAQ", questions="怎么开发票?", answer="备注抬头。",
                              content_type="faq", is_key_clause=0),
        ])
    # 手工 upsert:让「邮费」类查询向量命中第一条
    await store.upsert([ids[0], ids[1]], [[0.9] * 8, [0.1] * 8])

    class QueryAwareEmbedder:
        async def aembed_documents(self, texts):
            return [[0.9] * 8 if "邮费" in t else [0.1] * 8 for t in texts]

    tool = make_query_faq(session_factory, settings, embedder=QueryAwareEmbedder(), store=store)
    out = json.loads(await tool.ainvoke({"keyword": "邮费多少钱"}))
    assert out["results"] and out["results"][0]["answer"].startswith("满99包邮")
```

(注:`QueryAwareEmbedder.aembed_documents` 收到的是 `[keyword]` 单元素列表,按 `"邮费" in texts[0]` 分档;embed_query→embed_texts 链路的 8 维校验与 store 一致。)

- [ ] **Step 6: 跑集成测试确认通过**

Run: `uv run pytest tests/test_knowledge_tool_integration.py -q`
Expected: PASS

- [ ] **Step 7: dev-notes 追记 + commit**

```bash
git add -A && git commit -m "feat(ch03): query_faq 重写为向量语义检索——契约不变,fake 注入单测 + 全链路集成测试

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 14: 检索评估 + tool eval 翻正

**Files:**
- Create: `evals/run_retrieval_eval.py`
- Modify: `evals/run_tool_eval.py`(邮费 case 翻正)

**前置**:`.env` 已配 `EMBED_API_KEY`;建库已跑(Task 10 Step 5)。断言信号匹配的 blob 由 `category + questions + section_path` 拼成(**不含 answer**)——「满多少包邮」「退货运费谁出」「破损了怎么赔」这类 case 只有首个信号(章节标题)可达,微调 case 措辞时不得裁掉首个信号。

- [ ] **Step 1: 写检索评估脚本**

```python
# evals/run_retrieval_eval.py
"""ch03 检索标注评估:≥10 条标注问法(含换说法),走与 query_faq 完全相同的检索路径。

前置:.env 配 EMBED_API_KEY;build_knowledge 已跑完。
跑:env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY uv run python evals/run_retrieval_eval.py
退出码:全过 0,有败 1。断言:目标块(section_path/category 含期望关键词)落在 top-K 内。
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.db.engine import create_db_engine, create_session_factory
from app.knowledge.embeddings import embed_query, get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.repositories.knowledge_chunks import KnowledgeChunkRepo

# (问法, 目标信号:命中任一关键词即算召回)
CASES = [
    ("邮费是多少", ["邮费政策", "邮费是多少"]),
    ("运费怎么算", ["邮费政策", "邮费是多少"]),
    ("满多少包邮", ["邮费政策", "包邮"]),
    ("退货运费谁出", ["邮费政策", "退货邮寄费用"]),
    ("七天无理由退货要满足什么条件", ["七天无理由退货要满足什么条件", "退货总则"]),
    ("商品有问题怎么退", ["退货总则", "质量问题"]),
    ("退款多久到账", ["退货流程", "退款"]),
    ("发票怎么开", ["怎么开发票", "发票"]),
    ("你们多久能发货", ["多久发货", "发货"]),
    ("能指定用哪家快递吗", ["可以指定快递吗", "快递"]),
    ("破损了怎么赔", ["赔付标准", "商品破损"]),
    ("发货太慢了有赔偿吗", ["赔付标准", "发货超时"]),
]


async def main() -> int:
    settings = get_settings()
    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)
    embedder = get_embedder(settings)
    store = KnowledgeVectorStore(
        __import__("pymilvus", fromlist=["AsyncMilvusClient"]).AsyncMilvusClient(settings.milvus_uri),
        settings.milvus_collection, settings.embed_dim,
    )
    all_ok = True
    try:
        for q, signals in CASES:
            vector = await embed_query(embedder, q, settings.embed_dim)
            ids = await store.search_ids(vector, settings.faq_top_k)
            async with session_factory() as s:
                rows = await KnowledgeChunkRepo(s).get_by_ids(ids)
            blob = " ".join(f"{r.category} {r.questions} {r.section_path or ''}" for r in rows)
            hit = next((sig for sig in signals if sig in blob), None)
            all_ok &= hit is not None
            detail = f"命中[{hit}] ids={ids}" if hit else f"未命中 信号={signals} ids={ids} 取回={[r.questions for r in rows]}"
            print(f"[{'PASS' if hit else 'FAIL'}] {q} -> {detail}")
    finally:
        await engine.dispose()
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
```

(落码:`__import__` 换顶部正常 import。)

- [ ] **Step 2: 跑检索评估**

```bash
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY uv run python evals/run_retrieval_eval.py
```

Expected: 12/12 PASS。有 FAIL:先看目标块是否真的入库(section_path 拼写)、再考虑问法是否过偏;case 措辞可微调(评估集是活文档),但不得为了让它过而改断言语义。

- [ ] **Step 3: run_tool_eval.py 翻正邮费 case**

`evals/run_tool_eval.py` 的 CASES 改:

```python
CASES = [
    {"q": "订单 1001 的物流到哪了", "expect_tool": "query_logistics"},
    {"q": "退货政策是什么", "expect_tool": "query_faq", "expect_faq_rows_min": 1},
    # ch03 翻正:向量检索后「邮费」换说法也能召回(ch02 时此处 0 行漏召回)
    # 前置:build_knowledge 已跑完;知识库为空时本 case 必然翻红(query_faq 不再读 faq 表)
    {"q": "邮费是多少", "expect_tool": "query_faq", "expect_faq_rows_min": 1},
]
```

- [ ] **Step 4: 跑 tool 评估**

```bash
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY uv run python evals/run_tool_eval.py
```

Expected: 3/3 PASS(含「邮费是多少」≥1 行)。**这是验收 1 的直接证据,结果原样记进 dev-notes。**

- [ ] **Step 5: dev-notes 追记(含两个评估的实际输出摘要)+ commit**

```bash
git add -A && git commit -m "feat(ch03): 检索标注评估 12 问法 + tool eval 邮费 case 翻正(0行→≥1行)

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 15: README runbook + 全量验收 + 终审

**Files:**
- Modify: `README.md`(ch03 段)
- Modify: `dev-notes/ch03.md`(验收收口 + 终审段)

- [ ] **Step 1: README 补 ch03 段**

内容(沿用 ch02 段风格):前置(.env 三件套 + EMBED_API_KEY)→ `docker compose up -d`(首建含 ch03 表;存量卷手工 `docker exec -i ... < sql/ch03.sql` 一次)→ 建库 `uv run python -m app.jobs.build_knowledge`(重建 `--rebuild`)→ 挖矿演示 `uv run python -m app.jobs.seed_conversations` + `uv run python -m app.jobs.mine_qa` → 聊天页/curl 问「邮费是多少」验收 → 测试 `uv run pytest -q` → 三评估脚本命令 → 故障排查(出站代理 `--noproxy`/`env -u` 坑、SiliconFlow 401、Milvus 端口 19530、`insert 不得代替 upsert` 的实现注记)。

- [ ] **Step 2: 全量回归**

```bash
uv run pytest -q
```

Expected: 全绿(单测必跑;集成测试 MySQL/Milvus 在跑时全量执行)。**注意:ch03 集成测试的 `_isolation` fixture 会清空知识表,回归后知识库是空的,演示前必须先重建(Step 2.5)。**

- [ ] **Step 2.5: 重建知识库(回归清了表)**

```bash
uv run python -m app.jobs.build_knowledge
```

Expected: `[done]` 全量入库 + 向量化。

- [ ] **Step 3: 验收 1 演示(聊天链路)**

```bash
docker compose up -d && uv run uvicorn app.main:app --port 8001
curl -N --noproxy '*' -X POST http://127.0.0.1:8001/api/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id": "ch03-accept", "message": "邮费是多少"}'
```

Expected: SSE 事件流含 `tool` 帧 name=query_faq,最终 delta 回答引用运费/邮费政策内容(如满 99 包邮)。结果记 dev-notes。

- [ ] **Step 4: 验收 2 演示(中断重跑)**

```bash
# 造几条 pending(直接 SQL 模拟中断后遗留)
docker exec cs-ch02-mysql mysql -uroot -pcs_root_2026 ai_customer_service \
  -e "INSERT INTO knowledge_chunks (category, questions, answer, content_type) VALUES ('对话挖掘', '中断演示问法', '中断演示答案。', 'mined_qa');"
# 起建库,phase-b 进行中 Ctrl-C 杀掉(或等待窗口kill);再重跑
uv run python -m app.jobs.build_knowledge
docker exec cs-ch02-mysql mysql -uroot -pcs_root_2026 ai_customer_service \
  -e "SELECT vectorize_status, COUNT(*) FROM knowledge_chunks GROUP BY vectorize_status;"
```

Expected: 重跑后 `done` 全量、`pending` 归零,「中断演示问法」行 vector_id 已回填。结果记 dev-notes。

- [ ] **Step 5: 终审自查**

对照 spec §1 五条目标逐条打勾;跑 `uv run pytest -q` 与三个评估脚本各一次留结果;检查 §8 风险项(空结果两路径、坏向量处置、--rebuild 用 DELETE)在代码里落位。

- [ ] **Step 6: dev-notes 验收收口 + 终审段 + commit**

```bash
git add -A && git commit -m "docs(ch03): README runbook + 验收收口 + 终审

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## 任务依赖图

```
T1 基建 → T2 ORM+texts → T3 loader → T4 chunker → T9 文档+PhaseB(→T10 建库)→ T14 评估
                        ↘ T5 仓 → T11 抽取 → T12 挖矿
              T6 仓 ────────↗
              T7 embeddings → T8 milvus → T9/T10/T12/T13
T13 query_faq 重写(依赖 T5/T7/T8)→ T14
T15 收尾(依赖全部)
```

执行顺序即 T1→T15;T5/T6/T7 可与 T3/T4 并行(若子代理流水线允许多路)。
