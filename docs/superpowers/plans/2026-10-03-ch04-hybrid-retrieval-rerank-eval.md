# ch04 混合检索 + 重排 + 评估体系 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** query_faq 从 dense 单路升级为 Milvus 原生 BM25 + dense 混合检索(RRF 融合)+ bge-reranker-v2-m3 精排,配套口语改写、引用角标、拒答双闸与低置信度池、白名单作业运行器、50 题四策略评估体系与 `/rag-eval` 只读报告页。

**Architecture:** 检索器统一入口 `retrieve(strategy)` 供四策略对比与上线管线共用;Milvus 集合升级为五字段 schema(id/text+sparse(BM25 Function)/vector/category),drop 重建走 `build_knowledge --rebuild` 单入口;拒答双闸(检索闸在工具内、自评闸在生成侧)经注入的 `LowConfidenceSink` 落 `low_confidence_questions`;评估产物 `data/rag_eval.json` 是页面唯一真相(只读不重算),编造个案跨轮落 `faith_cases` 表。

**Tech Stack:** pymilvus 3.0.2(hybrid_search/Function/analyzer,已有)、httpx(升主依赖,重排客户端)、langchain-openai(已有)、SQLAlchemy async(已有)、pytest + integration marker(已有)。spec:`docs/superpowers/specs/2026-10-03-ch04-hybrid-retrieval-rerank-eval-design.md`。分支 `ch04-hybrid-retrieval-rerank-eval`(已建,不做 worktree,沿用 ch03 惯例)。

**已核实的 API 事实(本会话 Context7 官方文档,实现时不必再查,除非依赖漂移):**
- `AsyncMilvusClient.hybrid_search(collection_name, reqs: list[AnnSearchRequest], ranker, limit, output_fields=None, ...) -> list[list[dict]]`;hit dict 带 `"id"` / `"distance"`
- `AnnSearchRequest(data, anns_field, param={"metric_type": ...}, limit, expr=...)`;`expr` 与 `filter` 互斥,每路可带独立过滤表达式(category 先过滤后检索的承载点)
- `RRFRanker(k=60)`;`Function(name, function_type=FunctionType.BM25, input_field_names="text", output_field_names="sparse_vector")`——校验规则:恰好 1 个 VARCHAR/TEXT 输入 → 1 个 SPARSE_FLOAT_VECTOR 输出
- `FieldSchema` 原生支持 `enable_analyzer` / `analyzer_params`(dict);`MilvusClient.create_schema()` / `prepare_index_params()` 官方类方法;`create_collection(name, schema=..., index_params=..., consistency_level=...)`
- 带 BM25 Function 的集合:upsert 数据**不含** sparse 字段(服务端从 text 生成);检索时 sparse 路的 `data` 直接喂**原始查询文本**(全文检索语义)——此点 T5 集成测试钉死,不成立即停下问用户(工作要求 4)
- SiliconFlow `/v1/rerank` 请求 `{model, query, documents: [str], top_n}` → `{"results": [{"index", "relevance_score"}]}`(Jina/Cohere 兼容形态):T4 先真调冒烟钉死,字段对不上停下问用户

**通用规约(每个任务都适用):**
- 测试命令 `uv run pytest <path> -v`(cwd=仓库根);集成测试跑 `uv run pytest -m integration -q`(需 `docker compose up -d`,连不上自动 skip)
- 集成测试 fixtures 已有:conftest 的 `session_factory`(真 MySQL)、`clean_knowledge_tables`、`milvus_client`(随机集合名,测毕 drop)
- 每任务最后一步 = 在 `dev-notes/ch04.md` 的「任务流水」小节追加 `- [x] T#:一句话结果(要点/翻车)`(T1 负责创建该小节)+ commit;commit message 中文、结尾 `Co-Authored-By: Claude Code <noreply@anthropic.com>`
- Git Bash 终端跑 Python 输出中文,前置 `PYTHONIOENCODING=utf-8`;真外呼(embed/rerank/LLM)前置 `env -u http_proxy -u https_proxy`
- 全链路 async;工具执行层异常由 ToolRegistry 兜底,工具内部不 try/except 吞外呼异常(唯一例外:T2 的 sink 是 best-effort,自己吞异常)
- 前端三页(index.html / kb.html / rag_eval.html)按 spec 是 Vibe Coding 例外:不写前端测试,任务是「行为规格 + 手动验收点」,实现时与用户按效果迭代

---

### Task 1: 基建——配置、依赖、Makefile、ORM 两新表、规格手册入库

**Files:**
- Modify: `pyproject.toml`(httpx 升主依赖)
- Modify: `app/core/config.py`、`app/core/llm.py`、`.env.example`、`Makefile`
- Modify: `app/db/models.py`
- Modify: `app/jobs/build_knowledge.py`(CONTENT_TYPE_BY_NAME)、`app/api/routes_kb.py`(_content_type_for 复用同一张表)
- Create: `data/knowledge/商品规格手册.md` 已存在于工作区(未跟踪),本章 `git add`
- Test: `tests/test_config.py`(追加)、`tests/test_orm_models.py`(新建)

- [ ] **Step 1: httpx 升主依赖 + 配置字段**

```bash
uv add httpx
```

`app/core/config.py` Settings 的 ch03 段之后追加:

```python
    # ── ch04:混合检索与重排 ──
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_refusal_threshold: float = 0.3   # 检索闸占位值,评估跑出真实分数分布后校准
    judge_model: str = ""                   # 评估裁判模型;空 → 取 llm_model
    hybrid_candidates: int = 50             # hybrid 两路各召回条数
```

同文件 `faq_top_k` 默认值 3 → 10,注释改为「query_faq 召回条数(ch04 起带引用角标,Top-10)」。

`app/core/llm.py` 的 `get_chat_model` 加模型覆盖参数(裁判用):

```python
def get_chat_model(settings: Settings, temperature: float | None = None,
                   model: str | None = None) -> ChatOpenAI:
    return ChatOpenAI(
        model=model or settings.llm_model,
        ...
    )
```

`.env.example` 追加 ch04 段,并把 `FAQ_TOP_K=3` 行改为 `FAQ_TOP_K=10`(**本地 .env 同步改**——pydantic 会用 .env 值盖掉代码默认,不改则线上仍是 Top-3,引用契约降级;T20 runbook 里也要写这条迁移提示):

```
# ── ch04:混合检索与重排(SiliconFlow bge-reranker-v2-m3,与 embed 同 base_url/key)──
# RERANK_MODEL=BAAI/bge-reranker-v2-m3
# RERANK_REFUSAL_THRESHOLD=0.3
# JUDGE_MODEL=          # 评估裁判模型,留空取 LLM_MODEL
```

`Makefile` 追加:

```makefile
.PHONY: eval-rag

eval-rag:
	uv run python evals/run_rag_eval.py
```

- [ ] **Step 2: ORM 两新表模型(严格对齐 sql/ch04.sql DDL)**

`app/db/models.py` 追加(注意 ENUM 值顺序与 DDL 一致):

```python
class LowConfidenceQuestionORM(Base):
    __tablename__ = "low_confidence_questions"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    conversation_id: Mapped[int | None] = mapped_column(
        BIGINT(unsigned=True), ForeignKey("conversations.id"), nullable=True
    )
    raw_question: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(ENUM("retrieval_low_conf", "self_check", "user_feedback"))
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class FaithCaseORM(Base):
    __tablename__ = "faith_cases"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    eval_id: Mapped[str] = mapped_column(String(16), unique=True)
    bucket: Mapped[str] = mapped_column(String(24))
    query: Mapped[str] = mapped_column(String(512))
    strategy: Mapped[str] = mapped_column(String(24), default="hybrid_rerank")
    answer: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)
    citations: Mapped[list | None] = mapped_column(JSON, nullable=True)
    judge_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(ENUM("未解决", "已解决", "无需解决"), default="未解决")
    seen_count: Mapped[int] = mapped_column(INTEGER(unsigned=True), default=1)   # DDL: INT UNSIGNED——不是 BIGINT,评审曾抓到此漂移
    first_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    resolution: Mapped[str | None] = mapped_column(String(300), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
```

模块 docstring 的「六个 ORM」改为「八个 ORM」并注明对齐 ch04.sql。

- [ ] **Step 3: 规格手册入库 + content_type 显式映射**

`app/jobs/build_knowledge.py` 的 `CONTENT_TYPE_BY_NAME` 加 `"商品规格手册": "manual"`(复用 manual 的「questions=章节标题」规则,型号即问法,不新增 chunker 分支);`app/api/routes_kb.py` 顶部那份陈旧的模块级 `CONTENT_TYPE_BY_NAME`(第 29 行,死代码——`_content_type_for` 实际 import 自 build_knowledge)**删除**。`git add data/knowledge/商品规格手册.md`。

- [ ] **Step 4: 写失败测试**

`tests/test_orm_models.py`:

```python
"""ORM 与 sql/ch04.sql DDL 对齐:表名/列名/ENUM 值逐一对上(ch04 起 ORM 先行,灌表靠存量卷手工 DDL)。"""
from app.db.models import Base, FaithCaseORM, LowConfidenceQuestionORM


def test_new_tables_registered():
    assert {"low_confidence_questions", "faith_cases"} <= set(Base.metadata.tables)


def test_faith_case_columns_match_ddl():
    cols = {c.name: c for c in FaithCaseORM.__table__.columns}
    assert set(cols) == {"id", "eval_id", "bucket", "query", "strategy", "answer", "reason",
                         "citations", "judge_model", "status", "seen_count",
                         "first_seen_at", "last_seen_at", "resolution", "resolved_at"}
    status = cols["status"].type
    assert list(status.enums) == ["未解决", "已解决", "无需解决"]


def test_low_confidence_columns_match_ddl():
    cols = {c.name: c for c in LowConfidenceQuestionORM.__table__.columns}
    assert set(cols) == {"id", "conversation_id", "raw_question", "source", "reason", "created_at"}
    assert list(cols["source"].type.enums) == ["retrieval_low_conf", "self_check", "user_feedback"]
```

`tests/test_config.py` 追加(沿用该文件的 `_base_kwargs` 惯例,`_env_file=None` 屏蔽 .env——开发机 .env 里有 `FAQ_TOP_K=3`,不屏蔽会盖掉新默认值):

```python
def test_ch04_settings_defaults():
    s = Settings(**_base_kwargs())
    assert s.rerank_model == "BAAI/bge-reranker-v2-m3"
    assert s.rerank_refusal_threshold == 0.3
    assert s.judge_model == ""
    assert s.hybrid_candidates == 50
    assert s.faq_top_k == 10
```

- [ ] **Step 5: 跑测试 → PASS**

Run: `uv run pytest tests/test_orm_models.py tests/test_config.py -v`
Expected: 全 PASS。**注意:同文件既有的 `test_ch03_settings_defaults` 断言 `faq_top_k == 3`,默认值翻 10 后会红——把该断言同步改成 10**(新 `test_ch04_settings_defaults` 也钉 10,两处一致);Settings 构造在无 .env 时需显式传必填三元组,照 `_base_kwargs` 写法

- [ ] **Step 6: dev-notes 任务流水 + commit**

`dev-notes/ch04.md` 末尾创建:

```markdown
---

## 任务流水

- [x] T1: 配置/依赖/Makefile/ORM 两新表/规格手册入库——DDL 对齐测试通过
```

```bash
git add -A && git commit -m "feat(ch04): 基建——重排与裁判配置/ORM 两新表/规格手册入库/make eval-rag"
```

---

### Task 2: LowConfidenceRepo + 注入式 sink(best-effort)

**Files:**
- Create: `app/repositories/low_confidence.py`、`app/services/low_confidence_sink.py`
- Test: `tests/test_low_confidence_repo.py`(单测+集成)

- [ ] **Step 1: 写失败测试**

```python
"""low_confidence_questions 入池:repo 语义 + sink best-effort。"""
import json
import logging

import pytest

from app.db.models import LowConfidenceQuestionORM
from app.repositories.low_confidence import LowConfidenceRepo
from app.services.low_confidence_sink import make_low_conf_sink


@pytest.fixture
async def clean_lc_tables(session_factory):
    async with session_factory() as s:
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.commit()
    yield session_factory


@pytest.mark.integration
async def test_insert_returns_id_and_persists(clean_lc_tables):
    async with clean_lc_tables() as s:
        repo = LowConfidenceRepo(s)
        rid = await repo.insert(conversation_id=None, raw_question="量子猫砂盆怎么退",
                                source="self_check", reason="证据不足自评拒答")
        rows = (await s.execute(sa.select(LowConfidenceQuestionORM))).scalars().all()
    assert rid >= 1 and len(rows) == 1
    assert rows[0].raw_question == "量子猫砂盆怎么退"
    assert rows[0].source == "self_check"


@pytest.mark.integration
async def test_sink_writes_via_repo(clean_lc_tables):
    sink = make_low_conf_sink(clean_lc_tables)
    await sink("你们公司注册在哪", "retrieval_low_conf", "零召回", "c-1")
    async with clean_lc_tables() as s:
        n = len((await s.execute(sa.select(LowConfidenceQuestionORM))).scalars().all())
    assert n == 1            # conversation_id 非 DB 数字串 → 落 NULL(测试 InMemory 形态)


@pytest.mark.integration
async def test_sink_swallows_errors(caplog, monkeypatch):
    """sink 是 best-effort:写池失败绝不打断对话/工具主流程,只 warn。

    实现修正(T2 评审):计划原稿此处 `make_low_conf_sink(None)` 的错误源是「None 工厂被调用」,
    monkeypatch 的 insert 根本不会执行——测试假绿。实际实现改用 dummy asynccontextmanager 工厂,
    让 RuntimeError 真正来自 insert。"""
    async def boom(*a, **k):
        raise RuntimeError("db down")
    sink = make_low_conf_sink(dummy_factory)        # dummy_factory:@asynccontextmanager 假工厂
    monkeypatch.setattr("app.services.low_confidence_sink.LowConfidenceRepo.insert", boom)
    with caplog.at_level(logging.WARNING):
        await sink("q", "self_check", "r")          # 不抛
    assert any("入池失败" in r.getMessage() and "db down" in r.getMessage() for r in caplog.records)
```

(测试文件顶部补 `import sqlalchemy as sa`、`from sqlalchemy import text`;集成 fixture 依赖 conftest 的 `session_factory`。**前置:先给存量 MySQL 卷灌 `sql/ch04.sql` 两张新表**——initdb 只在首建卷执行,存量卷手工灌:`docker exec -i cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service < sql/ch04.sql`(Git Bash latin1 坑,charset 参数必带);T3 同此前置,不赘述。)

- [ ] **Step 2: 跑测试确认失败**(ModuleNotFoundError)

- [ ] **Step 3: 实现**

`app/repositories/low_confidence.py`:

```python
"""低置信度问题池(ch04):拒答原话入池,ch09 数据飞轮的入口。"""
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import LowConfidenceQuestionORM


class LowConfidenceRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def insert(self, *, conversation_id: int | None, raw_question: str,
                     source: str, reason: str | None) -> int:
        row = LowConfidenceQuestionORM(
            conversation_id=conversation_id, raw_question=raw_question,
            source=source, reason=reason,
        )
        self.session.add(row)
        await self.session.commit()
        return int(row.id)
```

`app/services/low_confidence_sink.py`:

```python
"""落池通道注入面:检索闸(工具内)与自评闸(ChatService)共用。

best-effort 契约:入池失败只 warn 不抛——拒答主流程不能因旁路写库挂掉。
conversation_id 兼容两种形态:DB 数字串转 int;InMemory 的 c- 前缀 id 落 NULL。
"""
import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.low_confidence import LowConfidenceRepo

logger = logging.getLogger(__name__)


def make_low_conf_sink(session_factory: async_sessionmaker[AsyncSession]):   # 不做 | None:唯一合法的 None 是消费方传 low_conf_sink=None,装配写错应构造期炸(T2 评审 Minor#3)
    async def sink(raw_question: str, source: str, reason: str,
                   conversation_id: int | str | None = None) -> None:
        try:
            cid: int | None = None
            if isinstance(conversation_id, int):
                cid = conversation_id
            elif isinstance(conversation_id, str) and conversation_id.isdecimal():   # isdecimal 非 isdigit:上标数字 isdigit 通过但 int() 炸(ConversationRepo 先例)
                cid = int(conversation_id)
            async with session_factory() as s:
                await LowConfidenceRepo(s).insert(
                    conversation_id=cid, raw_question=raw_question,
                    source=source, reason=reason,
                )
        except Exception as exc:    # noqa: BLE001 — best-effort 契约,见模块 docstring
            logger.warning("低置信度问题入池失败(不影响主流程) source=%s: %s", source, exc, exc_info=True)

    return sink
```

- [ ] **Step 4: 跑测试 → PASS**;Step 5: dev-notes + `git commit -m "feat(ch04): 低置信度问题池——repo + best-effort 注入式 sink"`

---

### Task 3: FaithCasesRepo——台账 upsert 语义(新增/复发/快照)与分页处置

**Files:**
- Create: `app/repositories/faith_cases.py`
- Test: `tests/test_faith_cases_repo.py`

- [ ] **Step 1: 写失败测试**

核心用例(完整写进测试文件,一行为一用例):

```python
"""faith_cases 台账:uk_eval_id 一题一行;复发退回未解决;resolved_at 保留标复发。"""

async def test_insert_new_case(seen):            # 首判 → seen_count=1, status=未解决, 返回 (id, recurred=False)
async def test_rejudge_updates_snapshot(seen):   # 再判 → answer/reason/citations 换新, seen_count=2, last_seen_at 刷新, 不新增行
async def test_recurrence_reopens(seen):         # 已解决 → 再判 → status=未解决, resolution 清空, resolved_at 保留(复发标记)
async def test_recurrence_reopens_wuyong(seen):  # 无需解决 → 再判 → 同上退回未解决
async def test_list_page_filter_and_total(seen): # status 页签过滤 + 总数;page/page_size 切片
async def test_set_resolution(seen):             # 标已解决:status/resolution/resolved_at 落;resolution 空串拒绝在 API 层做
async def test_stats(seen):                      # 各状态计数 + sum(seen_count) + distinct eval_id 数(台账累计行数据源)
```

`seen` fixture:预置一题 A01(已判一次)。全部标 `@pytest.mark.integration`。

- [ ] **Step 2: 跑测试确认失败**

- [ ] **Step 3: 实现 `app/repositories/faith_cases.py`**

```python
"""编造个案台账(ch04):报告会被重跑覆盖,个案的处置状态要跨轮长期管理。

一题一行(uk_eval_id):再判不新增行,快照更新成最近一次、seen_count+1;
已解决/无需解决又被判出 → 复发,状态退回「未解决」、resolution 清空、resolved_at 保留。
"""
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import FaithCaseORM


class FaithCasesRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def upsert_case(self, *, eval_id: str, bucket: str, query: str,
                          strategy: str, answer: str, reason: str,
                          citations: list[dict] | None, judge_model: str | None) -> tuple[int, bool]:
        """返回 (行 id, 是否复发)。复发 = 该题已有处置又被判出。"""
        row = (await self.session.execute(
            select(FaithCaseORM).where(FaithCaseORM.eval_id == eval_id))).scalar_one_or_none()
        recurred = row is not None and row.status != "未解决"
        if row is None:
            row = FaithCaseORM(eval_id=eval_id, bucket=bucket, query=query, strategy=strategy,
                               answer=answer, reason=reason, citations=citations,
                               judge_model=judge_model, status="未解决", seen_count=1)
            self.session.add(row)
        else:
            row.bucket, row.query, row.strategy = bucket, query, strategy
            row.answer, row.reason, row.citations = answer, reason, citations
            row.judge_model = judge_model
            row.seen_count += 1
            row.last_seen_at = func.now()
            if recurred:
                row.status = "未解决"
                row.resolution = None
        await self.session.commit()
        return int(row.id), recurred

    async def list_page(self, *, status: str | None = None, page: int = 1,
                        page_size: int = 10) -> tuple[list[FaithCaseORM], int]:
        stmt = select(FaithCaseORM).order_by(FaithCaseORM.last_seen_at.desc(), FaithCaseORM.id.desc())
        if status:
            stmt = stmt.where(FaithCaseORM.status == status)
        total = len((await self.session.execute(
            select(FaithCaseORM.id).where(*([FaithCaseORM.status == status] if status else []))
        )).scalars().all())
        rows = (await self.session.execute(
            stmt.offset((page - 1) * page_size).limit(page_size))).scalars().all()
        return list(rows), total

    async def set_resolution(self, case_id: int, status: str, resolution: str) -> bool:
        row = (await self.session.execute(
            select(FaithCaseORM).where(FaithCaseORM.id == case_id))).scalar_one_or_none()
        if row is None:
            return False
        row.status, row.resolution, row.resolved_at = status, resolution, func.now()
        await self.session.commit()
        return True

    async def stats(self) -> dict:
        rows = (await self.session.execute(select(FaithCaseORM))).scalars().all()
        by_status = {"未解决": 0, "已解决": 0, "无需解决": 0}
        for r in rows:
            by_status[r.status] += 1
        return {**by_status, "total_cases": len(rows),
                "total_seen": sum(r.seen_count for r in rows)}
```

- [ ] **Step 4: 跑测试 → PASS**;Step 5: dev-notes + commit `feat(ch04): 编造个案台账 repo——upsert 快照/复发退回/分页处置`

---

### Task 4: SiliconFlow 重排客户端 + embedder 进程级缓存(挂账 #1)

**Files:**
- Create: `app/knowledge/reranker.py`
- Modify: `app/knowledge/embeddings.py`(模块级缓存)
- Test: `tests/test_reranker.py`、`tests/test_knowledge_embeddings.py`(追加缓存用例)

- [ ] **Step 1: 重排真调冒烟(写代码前钉 API 形态)**

```bash
cd "E:\Project\personal\AI-Customer-Service" && env -u http_proxy -u https_proxy PYTHONIOENCODING=utf-8 uv run python - <<'EOF'
import httpx, os
from dotenv import load_dotenv; load_dotenv()
key = os.environ["EMBED_API_KEY"]
r = httpx.post("https://api.siliconflow.cn/v1/rerank",
    headers={"Authorization": f"Bearer {key}"},
    json={"model": "BAAI/bge-reranker-v2-m3", "query": "邮费多少",
          "documents": ["满99元包邮", "退货流程七步走"], "top_n": 2}, timeout=30)
print(r.status_code, r.json())
EOF
```

预期 200,响应含 `results: [{"index": 0, "relevance_score": <0~1 之间高分>}, ...]`。**字段名或结构对不上 → 停下问用户**(工作要求 4),把真实形态记进 dev-notes 再继续。

- [ ] **Step 2: 写失败测试(httpx MockTransport,不真外呼)**

```python
"""SiliconFlow /v1/rerank 客户端:请求形态/结果序/异常直抛;embedder 缓存。"""
import json

import httpx
import pytest

from app.knowledge.reranker import SiliconFlowReranker, get_reranker


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://api.siliconflow.cn/v1")


async def test_rerank_maps_index_and_score():
    def handler(request):
        body = json.loads(request.content)
        assert body["model"] == "BAAI/bge-reranker-v2-m3"
        assert body["documents"] == ["a", "b"]
        return httpx.Response(200, json={"results": [
            {"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]})
    r = SiliconFlowReranker(base_url="https://api.siliconflow.cn/v1", api_key="k",
                            model="BAAI/bge-reranker-v2-m3", client=_client(handler))
    out = await r.rerank("q", ["a", "b"], top_n=2)
    assert out == [(1, 0.9), (0, 0.2)]


async def test_rerank_empty_documents_short_circuits():
    r = SiliconFlowReranker(base_url="u", api_key="k", model="m",
                            client=_client(lambda req: pytest.fail("空文档不应外呼")))
    assert await r.rerank("q", [], top_n=5) == []


async def test_rerank_http_error_raises():
    r = SiliconFlowReranker(base_url="u", api_key="k", model="m",
                            client=_client(lambda req: httpx.Response(500, text="boom")))
    with pytest.raises(httpx.HTTPStatusError):
        await r.rerank("q", ["a"], top_n=1)


def test_get_reranker_cached_per_key(monkeypatch):
    """唯一构造处按 (base_url, key, model) 模块级缓存(挂账#1 同款)。"""
    ...
```

- [ ] **Step 3: 实现 `app/knowledge/reranker.py`**

```python
"""SiliconFlow 重排客户端(ch04):bge-reranker-v2-m3 走 /v1/rerank,与 embed 同厂同 key。

异常不吞:HTTP 失败直接抛,由调用方(工具层 ToolRegistry / 评估脚本)兜底。
唯一构造处 get_reranker,按 (base_url, api_key, model) 模块级缓存(ch03 挂账 #1 同款)。
"""
import httpx

_CACHE: dict[tuple[str, str, str], "SiliconFlowReranker"] = {}


class SiliconFlowReranker:
    def __init__(self, base_url: str, api_key: str, model: str,
                 client: httpx.AsyncClient | None = None, timeout: float = 30.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(
            headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout)

    async def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        resp = await self._client.post(f"{self._base_url}/rerank", json={
            "model": self._model if hasattr(self, "_model") else _model,
            "query": query, "documents": documents, "top_n": top_n,
        })
        resp.raise_for_status()
        return [(int(r["index"]), float(r["relevance_score"])) for r in resp.json().get("results", [])]
        # 评审修正(T4):宽松 `.get("results", [])` 被推翻——200 坏包体会静默变空结果,
        # 下游 T9 会落假零召回/T16 KPI 被污染;实现改为严格校验 + RerankInvalidError
        # (镜像 EmbeddingInvalidError),空合法 results 仍返 []。详见 dev-notes T4。


def get_reranker(settings) -> SiliconFlowReranker:
    key = (settings.embed_base_url, settings.embed_api_key, settings.rerank_model)
    if key not in _CACHE:
        _CACHE[key] = SiliconFlowReranker(
            base_url=settings.embed_base_url, api_key=settings.embed_api_key,
            model=settings.rerank_model)
    return _CACHE[key]
```

(实现时把 model 存进 `self._model`,构造函数补 `self._model = model`——上面片段以可读为先,以测试通过为准。)

- [ ] **Step 4: embedder 缓存(挂账 #1)**

`app/knowledge/embeddings.py` 的 `get_embedder` 加模块级 `_EMBED_CACHE: dict[tuple[str, str, str], OpenAIEmbeddings]`,按 (base_url, api_key, model) 缓存;对应单测:同参数两次调用返回同一实例,不同 key 各建。

- [ ] **Step 5: 全部测试 PASS**;Step 6: dev-notes + commit `feat(ch04): 重排客户端 + embedder 进程级缓存(挂账#1)`

---

### Task 5: Milvus 集合 v2——五字段 schema + BM25 Function + 生产写路径迁移 + SchemaMismatch fail-fast

**Files:**
- Modify: `app/knowledge/milvus_store.py`
- Modify: `app/jobs/vectorize.py`(**生产写路径迁移**:run_phase_b 是建库/挖矿/手工录入/补 pending 四条产线唯一的 Milvus 写入口,新 schema 下 2 字段 payload 会被拒收——`upsert(ids, vectors)` 改 `upsert_full(ids, texts, vectors, categories)`,texts 用该处已拼好的 `build_vector_text` 产物)
- Modify: `tests/test_milvus_store.py`(2 字段 `upsert` 的既有用例迁移到 `upsert_full`)、`tests/test_vectorize_job.py`(FakeStore 补 `upsert_full` 形态)、`tests/test_build_knowledge.py`、`tests/test_knowledge_tool_integration.py`(手工 upsert 处同步)

**注意:本任务是「schema 切换」原子步——store 新方法与唯一写路径同任务迁移,不留坏中间态。** 旧 2 字段 `upsert` 方法删除(dense 检索 `search_ids`/`search_with_scores` 保留,v2 schema 下 dense 单路照常工作)。

- [ ] **Step 1: 写失败测试**

单测(fake client,断言调用形态):

```python
async def test_ensure_collection_creates_v2_schema(fake_client):
    """新集合:create_collection 带 schema(5 字段 + BM25 Function)+ 双索引 + Strong。"""
    store = KnowledgeVectorStore(fake_client, "c", 1024)
    await store.ensure_collection()
    kwargs = fake_client.calls["create_collection"]
    schema = kwargs["schema"]
    names = [f.field_name for f in schema.fields]        # 以 pymilvus CollectionSchema.fields 实际属性为准
    assert names == ["id", "text", "sparse_vector", "vector", "category"]
    assert schema.functions and schema.functions[0].type == FunctionType.BM25
    assert kwargs["consistency_level"] == "Strong"
```

集成用例(真 Milvus;`milvus_client` fixture yield 的是 `(client, collection)` 元组,先解包):

```python
@pytest.mark.integration
async def test_full_roundtrip_hybrid_and_bm25(milvus_client):
    """真集合:全字段 upsert(不含 sparse)→ dense/bm25 单路 + hybrid RRF 各能检回;
    BM25 路对型号词「MH-LP100」命中(验收 2 的机制前提:chinese analyzer 不吞型号串)。
    不成立 → 停下问用户,不自行换 analyzer 方案。"""
    client, name = milvus_client
    store = KnowledgeVectorStore(client, name, 1024)
    await store.ensure_collection()
    vec_a, vec_b = [1.0] + [0.0] * 1023, [0.0] * 1023 + [1.0]
    await store.upsert_full(ids=[1, 2],
                            texts=["智能猫砂盆 Pro(型号 MH-LP100)\nApp 远程监控",
                                   "退货流程七步走"],
                            vectors=[vec_a, vec_b],
                            categories=["商品规格手册", "退货政策"])
    dense = await store.search_dense_ids(vec_a, 2)
    bm25 = await store.search_bm25_ids("MH-LP100 猫砂盆", 2)
    hybrid = await store.hybrid_search_ids("MH-LP100 猫砂盆", vec_a, 2)
    assert dense[0][0] == 1 and bm25[0][0] == 1 and hybrid[0][0] == 1
    cat = await store.hybrid_search_ids("猫砂盆", vec_b, 2, category="退货政策")
    assert cat == [] or cat[0][0] != 1       # category 过滤把规格手册挡掉


@pytest.mark.integration
async def test_schema_mismatch_fail_fast(milvus_client):
    """ch03 旧 schema(快建 {id, vector})→ ensure_collection 抛 SchemaMismatchError 提示 rebuild。"""
    client, name = milvus_client
    # 先用旧快速路径建一个 {id, vector} 集合,再 ensure → SchemaMismatchError,消息含「--rebuild」
```

- [ ] **Step 2: 跑测试确认失败**

- [ ] **Step 3: 实现(milvus_store.py 扩展)**

保留 dense 检索 `search_ids`/`search_with_scores`(v2 schema 下 dense 单路照常;count 换 `output_fields=["count(*)"]`,挂账 #2);旧 2 字段 `upsert` 删除(见本任务 Files 声明)。新增:

```python
class SchemaMismatchError(RuntimeError):
    """集合存在但不是 ch04 五字段 schema(缺 text):必须 rebuild,不能在线双 schema。"""


async def ensure_collection(self) -> None:
    if await self.client.has_collection(self.collection):
        await self._assert_v2_schema()
        return
    schema = AsyncMilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=2000,
                     enable_analyzer=True, analyzer_params={"type": "chinese"})
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=self.dim)
    schema.add_field(field_name="category", datatype=DataType.VARCHAR, max_length=255)
    schema.add_function(Function(name="text_bm25", function_type=FunctionType.BM25,
                                 input_field_names="text", output_field_names="sparse_vector"))
    index_params = AsyncMilvusClient.prepare_index_params()
    index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
    index_params.add_index(field_name="sparse_vector", index_type="SPARSE_INVERTED_INDEX",
                           metric_type="BM25")
    await self.client.create_collection(self.collection, schema=schema,
                                        index_params=index_params, consistency_level="Strong")

async def _assert_v2_schema(self) -> None:
    desc = await self.client.describe_collection(self.collection)
    names = {f["name"] for f in desc.get("fields", [])}
    if "text" not in names or "sparse_vector" not in names:
        raise SchemaMismatchError(
            f"集合 {self.collection} 是 ch03 旧 schema(缺 text/sparse_vector),"
            "请跑 build_knowledge --rebuild 重建后再用(ch04 schema 不兼容,不做在线迁移)")

async def upsert_full(self, ids, texts, vectors, categories) -> None:
    # 长度不齐显式炸(沿用 ch03 卫语句传统);sparse 不写——服务端 BM25 Function 从 text 生成
    ...
async def search_dense_ids(self, vector, top_k, category=None) -> list[tuple[int, float]]: ...
async def search_bm25_ids(self, query_text, top_k, category=None) -> list[tuple[int, float]]:
    # client.search(data=[query_text], anns_field="sparse_vector", param={"metric_type": "BM25"}, limit=top_k, expr=...)
async def hybrid_search_ids(self, query_text, query_vector, top_k, category=None,
                            candidates: int = 50) -> list[tuple[int, float]]:
    # dense_req + sparse_req 各 limit=candidates → RRFRanker(k=60) → limit=top_k
    # category 非空 → 两路都带 expr(值转义:反斜杠与双引号)
```

category expr 构造为独立纯函数 `_category_expr(category) -> str | None`(转义可单测:`cat"egory` → `category == "cat\"egory"`)。

**同任务迁移写路径** `app/jobs/vectorize.py::run_phase_b`:Milvus 写入行改为 `upsert_full(ids, texts, vectors, categories)`(texts = 该处已有的 `build_vector_text` 批产物,categories = 各 chunk 的 category);`VectorizeDeps` 不变。四个消费方(build_knowledge Phase B / mine_qa / routes_kb 手工录入 / 补 pending)自动随迁,不用各自改。对应既有测试同步:`tests/test_vectorize_job.py` 的 FakeStore 把 `upsert` 换成 `upsert_full`(记录调用供断言),`tests/test_milvus_store.py` 的 2 字段 upsert 用例(`test_upsert_overwrites_same_pk` / `test_search_returns_ranked_ids`)迁 `upsert_full`,`tests/test_build_knowledge.py`、`tests/test_knowledge_tool_integration.py` 的手工 upsert 处同形迁移。

- [ ] **Step 4: 全部测试 PASS**(docker compose up -d 状态下跑集成);Step 5: dev-notes + commit `feat(ch04): Milvus 集合 v2——BM25 Function/chinese analyzer/RRF hybrid/SchemaMismatch fail-fast`

---

### Task 6: 检索器——四策略统一入口 + 首尾放置纯函数

**Files:**
- Create: `app/knowledge/retriever.py`
- Test: `tests/test_retriever.py`

- [ ] **Step 1: 写失败测试**

```python
"""四策略分发(fake store/reranker/embedder 注入)+ 首尾放置纯函数。"""

async def test_dense_uses_dense_ids_only(): ...
async def test_bm25_passes_raw_text(): ...
async def test_hybrid_no_rerank_call(): ...
async def test_hybrid_rerank_candidates_then_topn():
    """hybrid 取 hybrid_candidates 候选 → rerank top_n=top_k → 按分数降序;reranker 只收到候选数的 documents。"""
async def test_hybrid_rerank_orders_by_score_desc(): ...
async def test_category_filter_passed_through_all_strategies(): ...

def test_interleave_first_last():
    assert interleave_first_last(1) == [1]
    assert interleave_first_last(2) == [1, 2]
    assert interleave_first_last(5) == [1, 3, 4, 5, 2]     # 第 1 名开头、第 2 名收尾
```

- [ ] **Step 2: 跑测试确认失败**

- [ ] **Step 3: 实现**

```python
"""检索器(ch04):四策略统一入口,评估与上线管线共用同一实现。

策略:dense / bm25 单路直取;hybrid 两路 RRF;hybrid_rerank 在 hybrid 候选上重排。
异常不吞(embed/rerank/Milvus 失败直接抛,由 ToolRegistry / 评估脚本兜底)。
"""
Strategy = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


def interleave_first_last(k: int) -> list[int]:
    """证据装进 prompt 的顺序:第 1 名开头、第 2 名收尾(lost-in-the-middle 缓解),其余居中。"""
    if k <= 2:
        return list(range(1, k + 1))
    return [1, *range(3, k + 1), 2]


async def retrieve(*, store, reranker, query_text: str, query_vector: list[float],
                   strategy: Strategy, top_k: int,
                   category: str | None = None, candidates: int = 50) -> list[tuple[int, float]]:
    if strategy == "dense":
        return await store.search_dense_ids(query_vector, top_k, category)
    if strategy == "bm25":
        return await store.search_bm25_ids(query_text, top_k, category)
    if strategy == "hybrid":
        return await store.hybrid_search_ids(query_text, query_vector, top_k, category, candidates)
    # hybrid_rerank:候选集重排,按 relevance_score 降序取 top_k
    cand = await store.hybrid_search_ids(query_text, query_vector, candidates, category) \
        if candidates > top_k else \
        await store.hybrid_search_ids(query_text, query_vector, top_k, category)
    if not cand:
        return []
    scores = dict(await reranker.rerank(query_text, [str(cid) for cid, _ in cand], top_n=top_k))
    ...
```

**注意(实现时纠正):** rerank 的 documents 必须是**证据文本**,不是 id 串——工具层(T9)持有 chunk 原文,所以 rerank 调用放工具层组装、`retrieve` 的 hybrid_rerank 分支改为接受 `rerank_texts: list[str]` 参数或把重排上提到 `retrieve_hybrid_rerank` 辅助函数。计划钉死接口:**`retrieve` 只做检索融合(dense/bm25/hybrid),`retrieve_with_rerank(...)` 负责候选→重排→按分排序**,入参带 `texts_by_id: dict[int, str]`;T9 工具与 T16 评估都调它。测试对应调整:reranker 收到的是 id 对应的文本。

- [ ] **Step 4: 测试 PASS**;Step 5: dev-notes + commit `feat(ch04): 检索器四策略 + 首尾放置纯函数`

---

### Task 7: Query 改写——口语归一 + 同义词扩展(检索侧)

**Files:**
- Create: `app/prompts/query_rewrite.py`、`app/knowledge/query_rewrite.py`
- Test: `tests/test_query_rewrite.py`

- [ ] **Step 1: 写失败测试**

```python
"""改写 JSON 解析与降级:合法 JSON/带代码围栏/非法输出/LLM 抛异常 → 都不挡检索。"""

async def test_parse_normal_json(fake_llm):       # {"normalized": "...", "synonyms": ["..."]}
async def test_parse_json_in_code_fence(fake_llm): ...
async def test_fallback_on_garbage(fake_llm):     # 输出非 JSON → (原话, [])
async def test_fallback_on_llm_error(fake_llm):   # ainvoke 抛 → (原话, [])
async def test_synonyms_capped(fake_llm):         # 同义词截到 ≤5 个、去空串
```

fake_llm:对象带 `async def ainvoke(self, messages) -> AIMessage(content=...)`(或 RunnableLambda,与 ch03 抽取测试同风格)。

- [ ] **Step 2: 确认失败**;Step 3: 实现

`app/prompts/query_rewrite.py`(纯 Prompt,TDD 例外——效果验证在 T16 评估集 C 桶):

```python
QUERY_REWRITE_SYSTEM_PROMPT = """你是电商客服的检索查询改写器。把用户的口语化问题改写成适合检索知识库的标准问法,并给出少量同义说法。

要求:
1. normalized:去掉语气词与口语冗余,保留关键实体(型号、政策名),一个完整问句
2. synonyms:0-5 个与问句同义的不同说法(换词不换义),没有就给空数组
3. 只输出 JSON:{"normalized": "...", "synonyms": ["...", "..."]},不要任何多余文字
示例:
输入「买贵了能退差价不」→ {"normalized": "价格保护怎么申请", "synonyms": ["买完降价了能补差价吗", "价保怎么弄"]}"""
```

`app/knowledge/query_rewrite.py`:

```python
"""Query 理解(ch04):口语归一 + 同义词扩展,只作用于检索侧,不落库不拆存。

改写是增益不是闸门:解析失败/上游异常一律降级为 (原话, []),绝不挡检索。
"""
@dataclass
class RewriteResult:
    normalized: str
    synonyms: list[str]

async def rewrite_query(llm, query: str) -> RewriteResult:
    try:
        msg = await llm.ainvoke([SystemMessage(QUERY_REWRITE_SYSTEM_PROMPT), HumanMessage(query)])
        data = _parse_json(msg.text)            # 容忍代码围栏;失败抛 ValueError
        normalized = str(data.get("normalized") or "").strip() or query
        synonyms = [str(s).strip() for s in (data.get("synonyms") or []) if str(s).strip()][:5]
        return RewriteResult(normalized, synonyms)
    except Exception:                            # noqa: BLE001 — 降级契约
        return RewriteResult(query, [])
```

- [ ] **Step 4: 测试 PASS**;Step 5: dev-notes + commit `feat(ch04): query 改写——归一+同义词扩展,失败降级不挡检索`

---

### Task 8: System Prompt 替换——拒答取代一般规则兜底 + 引用角标 + 负面知识

**Files:**
- Modify: `app/prompts/chat.py`
- Test: `tests/test_prompts.py`(追加)

- [ ] **Step 1: 写失败测试(断言新文案在、旧兜底不在)**

```python
def test_system_prompt_has_citation_and_refusal():
    p = CUSTOMER_SERVICE_SYSTEM_PROMPT
    assert "[n]" in p and "【无法回答】" in p          # 引用角标 + 自评拒答标记
    assert "一般规则" not in p                          # ch03 兜底条款必须删干净
    assert "不承诺" in p or "禁止承诺" in p             # 负面知识清单
    assert "到账" in p                                  # 具体负面项点名到账时间
```

- [ ] **Step 2: 确认失败**;Step 3: 重写 `CUSTOMER_SERVICE_SYSTEM_PROMPT`

在 ch02 版本基础上(角色/语气/订单工具规则/转人工规则保留),工具使用规则第 2 条替换为:

```
2. 退换货、发货、发票等政策类问题 → 先调 query_faq 检索知识库。回答必须且只基于检索返回的证据,引用哪条证据就在句末标注对应角标 [n](n 为证据列表里的序号)。检索未命中或工具提示证据不足时,输出以「【无法回答】」开头的说明(告知用户暂无对应知识、已记录反馈),禁止按常识或经验编造政策细节
   # T8 修正(实现者裁决,协调者确认):本行原文结尾「禁止按一般规则或常识编造」与 Step 1 断言
   # `"一般规则" not in p` 自相矛盾——按测试裁决(全串禁令是更强保证,防兜底措辞回潮),禁语改
   # 「常识或经验」;计划原文作废以此为准
```

行为约束追加负面知识清单:

```
- 禁止承诺的事项(负面知识):不承诺退款/到账的具体时间与日期,不承诺赔偿金额与比例,不承诺补货与发货的具体时间,不承诺任何价格调整;相关诉求一律引导以商品页展示、平台规则或人工客服确认为准
```

- [ ] **Step 4: 测试 PASS + `uv run pytest tests/ -q -m "not integration"` 全绿**(prompt 变更影响面大,全单测回归);Step 5: dev-notes + commit `feat(ch04): System Prompt——拒答取代一般规则兜底,引用角标与负面知识清单`

---

### Task 9: query_faq 工具 v2——新契约 + 检索闸 + sink 接线

**Files:**
- Modify: `app/tools/knowledge.py`(重写)、`app/tools/__init__.py`(签名加 sink)
- Test: `tests/test_tools_knowledge.py`(重写用例)、`tests/test_knowledge_tool_integration.py`(真链路,追加)

- [ ] **Step 1: 写失败测试(fake 注入,复用现有 fake embedder/store 风格)**

```python
"""query_faq v2:出参带 n/chunk_id/section_path/score;category 可选过滤;
检索闸(分数低/零召回)→ 落池 + 拒答 hint;同义词只进 BM25 文本。"""

async def test_v2_contract_fields_and_n_ordering(fake_stack):
    """出参 items 含 n(1..10 重排序号)/chunk_id/section_path/question/answer/category/score;
    数组顺序 = 首尾放置序(interleave_first_last),n 随条目走。"""

async def test_synonyms_only_in_bm25_query(fake_stack):
    """bm25 路 query_text = normalized + synonyms 拼接;dense 路向量由 normalized 生成。"""

async def test_retrieval_gate_low_score(fake_stack):
    """rerank top1 分数 < 阈值 → results=[]、hint 含「证据不足」、sink 被调 source=retrieval_low_conf。"""

async def test_zero_recall_also_pools(fake_stack):
    """检索空 → results=[]、sink 被调(reason=零召回)。"""

async def test_category_filter_forwarded(fake_stack): ...

async def test_empty_keyword_guard_unchanged(fake_stack):   # 空 keyword → 未命中 JSON,不外呼不落池
```

fake_stack 组成:fake embedder(定长向量)、fake store(预置若干 (id,text,category,固定向量),记录每路调用入参)、fake reranker(返回预设分数序列)、**fake rewriter(RunnableLambda 返回固定 `{"normalized": ..., "synonyms": [...]}`,否则真外呼)**、fake sink(记录调用)、settings(小阈值便于触发闸)。

- [ ] **Step 2: 确认失败**;Step 3: 重写 `make_query_faq`

```python
def make_query_faq(session_factory, settings=None, *, embedder=None, store=None,
                   reranker=None, rewriter=None, low_conf_sink=None,
                   conversation_id: str | None = None):
    """生产路径依赖懒构造(首调缓存);测试全 fake 注入。

    rewriter:改写 LLM,缺省懒构造 get_chat_model(settings, temperature=0)——
    与 ExtractionService.override_runnable 同款注入面,测试注入 fake(返回固定 JSON 的
    RunnableLambda),否则单测会真外呼改写模型。
    low_conf_sink:make_low_conf_sink 产物,签名 (raw_question, source, reason, conversation_id)——
    conversation_id 由本工厂闭包绑定(build_tools 传入)。
    """
```

工具函数体流程(入参 `keyword: str, category: str = ""`):

```
1. keyword 空白守卫 → {"results": [], "hint": 未命中文案}(新文案,不落池不外呼)
2. deps 懒构造;rewrite = await rewrite_query(rewriter, keyword)
3. query_vector = await embed_query(embedder, rewrite.normalized, dim)
4. 检索+回查:hybrid 候选(candidates=settings.hybrid_candidates, expr=category)
   → get_by_ids 回查 MySQL(按序滤缺行)→ texts_by_id = build_vector_text(questions/answer/category)
5. rerank: reranker.rerank(rewrite.normalized, [texts_by_id...], top_n=faq_top_k)
6. 闸:结果空 → 零召回落池 + hint;最高分 < settings.rerank_refusal_threshold
   → 落池("重排 top1 分数 X 低于阈值 Y")+ hint「检索证据不足,请告知用户暂无法回答」
7. 出参:按重排分数序取 top_k → n=1..k → interleave_first_last(k) 重排数组序
   → items: {"n", "chunk_id", "section_path", "question", "answer", "category", "score"(round4)}
   → {"results": items}(命中不带 hint)
```

`app/tools/__init__.py` 的 `build_tools` 加 `low_conf_sink=None` 参数并传入 make_query_faq。

- [ ] **Step 4: 测试 PASS**;Step 5: dev-notes + commit `feat(ch04): query_faq v2——引用契约/检索闸/同义词检索侧扩展`

---

### Task 10: ChatService——sources 事件 + 自评闸落池 + 装配接线

**Files:**
- Modify: `app/services/chat_service.py`、`app/main.py`、`app/tools/__init__.py`(如 T9 未完)
- Test: `tests/test_chat_service.py`(追加用例)

- [ ] **Step 1: 写失败测试(fake LLM/store/sink,沿用现有测试形态)**

```python
async def test_sources_event_emitted_after_tool_done():
    """第一调用带 query_faq tool_call,工具结果 JSON 含 results →
    事件序 delta* → tool(running) → tool(done) → sources(items=results) → delta* → done。"""

async def test_sources_absent_on_miss():
    """工具结果 results=[] → 无 sources 事件。"""

async def test_self_check_gate_pools_on_marker():
    """第二次调用输出以「【无法回答】」开头 → sink(message, "self_check", 拒答文本摘录) 被调;
    拒答文本照常走 delta(用户可见)。"""

async def test_no_sink_no_crash():
    """low_conf_sink=None(ch01 形态)→ 标记检测跳过,不炸。"""
```

- [ ] **Step 2: 确认失败**;Step 3: 实现

`ChatService.__init__` 加 `low_conf_sink=None`;`stream_reply` 两处:

```
A. 工具循环内,name=="query_faq" 且 ok 时:
   try 解析 tmsg.content JSON,若 items=doc["results"] 非空:
       yield {"type": "sources", "conversation_id": conversation_id, "items": items}
       # conversation_id 随帧带出(spec §6 事件形态;路由 meta 帧已有,但 sources 自带省得前端关联)
   except Exception: 不产出 sources(工具内容永远是我们自己拼的 JSON,防御而已)
B. 第二次调用流结束、拼接 second_parts 后:
   if text.startswith("【无法回答】") and self.low_conf_sink:
       await self.low_conf_sink(message, "self_check", text[:200], conversation_id)
       # conversation_id 必传:spec 目标 5 的入池字段含来源会话,sink 签名第 4 参
```

(自动化覆盖为 fake-LLM 链;真 LLM 全链路(sources 帧+拒答落池)的手动验收在 T20 Step 4/5——spec §10 集成行的该条目以手动取证收口。)

`app/main.py` 装配:`low_conf_sink = make_low_conf_sink(session_factory)`(engine 非 None 时),同时传 ChatService 与 `partial(build_tools, session_factory, low_conf_sink=low_conf_sink)`;InMemory 单测形态两者皆 None。`app/tools/__init__.py::build_tools` 签名补 `low_conf_sink=None, conversation_id`(现有),make_query_faq 收 `low_conf_sink=low_conf_sink, conversation_id=conversation_id`。

**装配补充(T4 评审发现的超时预算,协调者决策)**:上线管线 query_faq 现在含改写 LLM + embed + hybrid + rerank 多个外呼,5s 的 `tool_timeout_seconds` 撑不住,且 ToolRegistry 重试会乘 3 倍。修法:①`app/tools/registry.py` 的 ToolRegistry 加可选 `timeouts: dict[str, float] | None`,execute 内 `timeout = (self.timeouts or {}).get(name, self.timeout_seconds)`;②`app/core/config.py` 加 `faq_tool_timeout_seconds: float = 20.0`;③ChatService 构造透传 `tool_timeouts={"query_faq": settings.faq_tool_timeout_seconds}`(ChatService 加同名参数传给 ToolRegistry);④main 装配时传入;⑤registry 单测:override 命中与回退默认各一例;其余工具维持 5s 不变。

- [ ] **Step 4: 测试 PASS + 全单测回归**;Step 5: dev-notes + commit `feat(ch04): SSE sources 事件 + 自评闸落池 + 装配接线 + query_faq 工具超时预算`

---

### Task 11: 白名单作业运行器 JobRunner + /api/jobs

**Files:**
- Create: `app/core/jobs.py`、`app/api/routes_jobs.py`
- Modify: `app/main.py`(注入面)
- Test: `tests/test_jobs_runner.py`、`tests/test_jobs_api.py`

- [ ] **Step 1: 写失败测试**

```python
"""JobRunner:白名单/串行/日志缓冲/失败态;API:404/409/轮询。"""

async def test_unknown_name_rejected():
    with pytest.raises(JobNotFound): await runner.start("rm -rf /", {})
async def test_serial_execution_conflict():
    """长作业运行中再 start → JobBusyError。"""
async def test_log_captured_and_status_transitions():
    """running → done;print 进日志缓冲(环形,maxlen 截断);返回值入日志。"""
async def test_failed_job_records_error():
    """作业抛异常 → status=failed,error 含异常摘要,进程不崩。"""
async def test_log_ring_buffer_maxlen():
    """>500 行只留最后 500。"""

# API(test client,create_app 注入 fake registry)
async def test_post_returns_job_id_and_get_polls(): ...
async def test_post_unknown_name_404(): ...
async def test_post_when_busy_409(): ...
```

- [ ] **Step 2: 确认失败**;Step 3: 实现

`app/core/jobs.py`:

```python
"""白名单作业运行器(ch04):前端只传作业名,传不进任何命令片段。

- 注册表:名字 → 异步 callable(params: dict) -> None;callable 由装配层用闭包绑依赖
- 全局串行(asyncio.Lock):同时只跑一个,占用时 JobBusyError(前端 409)——
  作业多为分钟级重活且共享 stdout 重定向,串行换确定性
- 日志:redirect_stdout 进环形缓冲(maxlen=500)并回显真 stdout;内存态,重启即清
  (产物/落库才是真相,作业状态不是)
"""
import asyncio, contextlib, io, sys, traceback
from collections import deque
from datetime import datetime


class JobNotFound(KeyError): ...
class JobBusyError(RuntimeError): ...


class _Tee(io.TextIOBase):
    def __init__(self, ring: deque, echo: io.TextIOBase) -> None: ...
    def write(self, s: str) -> int:
        for line in s.splitlines():          # 空行跳过,增量行进缓冲
            if line.strip(): self.ring.append(line)
        return self.echo.write(s) or len(s)  # 同时回显终端

class JobRunner:
    def __init__(self, registry: dict[str, callable], max_log: int = 500) -> None:
        self._registry, self._lock = registry, asyncio.Lock()
        self._jobs: dict[str, dict] = {}
        self._seq = 0
        self._max_log = max_log

    def names(self) -> list[str]: return sorted(self._registry)

    async def start(self, name: str, params: dict | None = None) -> str:
        if name not in self._registry:
            raise JobNotFound(name)
        if self._lock.locked():
            raise JobBusyError(f"作业 {name} 无法启动:已有作业在跑")
        self._seq += 1
        job_id = f"job-{self._seq}"
        self._jobs[job_id] = {"id": job_id, "name": name, "status": "running",
                              "log": deque(maxlen=self._max_log), "started_at": datetime.now().isoformat(timespec="seconds"),
                              "finished_at": None, "error": None}
        asyncio.create_task(self._run(job_id, name, dict(params or {})))
        return job_id

    async def _run(self, job_id: str, name: str, params: dict) -> None:
        job = self._jobs[job_id]
        async with self._lock:
            ring, echo = job["log"], sys.stdout
            try:
                with contextlib.redirect_stdout(_Tee(ring, echo)):
                    await self._registry[name](params)
                job["status"] = "done"
            except Exception as exc:     # noqa: BLE001 — 作业失败是状态不是崩溃
                job["status"], job["error"] = "failed", f"{type(exc).__name__}: {exc}"
                job["log"].append(f"[error] {job['error']}")
                traceback.print_exc()
            finally:
                job["finished_at"] = datetime.now().isoformat(timespec="seconds")

    def get(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        return {**job, "log": list(job["log"])}
```

`app/api/routes_jobs.py`:

```python
def create_jobs_router(runner: JobRunner) -> APIRouter:
    router = APIRouter(prefix="/api/jobs")

    class JobStartIn(BaseModel):
        name: str
        params: dict = {}

    @router.post("")
    async def start_job(body: JobStartIn):
        try:
            job_id = await runner.start(body.name, body.params)
        except JobNotFound:
            raise HTTPException(404, f"未知作业: {body.name};可用: {runner.names()}")
        except JobBusyError as exc:
            raise HTTPException(409, str(exc))
        return {"job_id": job_id}

    @router.get("")
    async def list_jobs(): return runner.list_jobs()

    @router.get("/{job_id}")
    async def job_status(job_id: str):
        job = runner.get(job_id)
        if job is None:
            raise HTTPException(404, f"未知作业: {job_id}")
        return job
    return router
```

(`list_jobs` 在 runner 上补一个最近作业视图。实现细节两处:`create_task` 的返回值存进 `self._bg: set` 并 `add_done_callback(self._bg.discard)`——fire-and-forget 任务可能被 GC;`start()` 的 `locked()` 检查与 `lock` 获取间存在良性竞态(两个并发 start 可能都过检、随后串行排队而非 409),记注释接受,不加双检。)`app/main.py`:engine 非 None 时 `app.state.jobs = build_default_registry(...)` → JobRunner → 挂 router;支持 `create_app(job_runner=None)` 注入(测试用 fake registry)。

- [ ] **Step 4: 测试 PASS**;Step 5: dev-notes + commit `feat(ch04): 白名单作业运行器——串行/日志环形缓冲/api/jobs`

---

### Task 12: /kb 五直调端点迁移到 runner + kb.html 改造(Vibe)

**Files:**
- Modify: `app/api/routes_kb.py`(删五个 POST)、`app/core/jobs.py`(默认注册表工厂 `build_default_registry` 与 JobRunner 同文件,不另开 job_registry.py)、`app/main.py`、`app/static/kb.html`
- Test: `tests/test_kb_api.py`(五作业回归改走 /api/jobs)、`tests/test_app_assembly.py`(如涉装配)

**本任务前端部分是 Vibe Coding 例外:行为规格如下,实现时与用户对效果迭代,不写前端测试。**

- [ ] **Step 1: 默认注册表工厂**

`build_default_registry(session_factory, settings, *, embedder=None, store=None) -> dict[str, callable]`,四个闭包(eval-rag 由 T16 加注册):

```python
"build-knowledge":   params {"rebuild": bool} → build_knowledge.main(data_dir=DATA_DIR, rebuild=p["rebuild"],
                                          deps_for_test=VectorizeDeps(...) if 注入了 fake embedder/store else None)
                                      # deps_for_test 钉死:测试步要求 fake 注入,build_knowledge.main 现成支持
"seed-conversations": lambda p: seed_conversations.main()
"mine-qa":           → mine_qa.mine_once(session_factory, store_, settings.mine_batch_sessions)(store_ 懒构造同 _real_deps)
"vectorize":         → ensure_collection + run_phase_b(VectorizeDeps(...))(懒构造同上)
```

(`eval-rag` 不在本任务注册——T16 实现评估主程序时才加进工厂,避免注册表里出现不可调用的占位。)

params 校验:各闭包自己只读取白名单字段(`p.get("rebuild", False)`),其余忽略。

- [ ] **Step 2: 写失败测试(迁移回归)**

```python
"""五作业经 /api/jobs 端到端(替换原五 POST 端点直调测试):POST → 轮询 done → 断言效果。"""
async def test_build_job_via_api(...):        # fake embedder/store 注入 registry → build → done,chunks 落库
async def test_seed_job_via_api(...): ...
async def test_mine_job_via_api(...): ...     # fake LLM 注入(extraction_runnable 同款注入面,mine 的 fake 形态沿用 test_mine_qa)
async def test_vectorize_job_via_api(...): ...
async def test_kb_post_endpoints_removed(...):  # POST /api/kb/build 等 → 404/405
```

- [ ] **Step 3: 实现——routes_kb.py 删五个 POST,main.py 组装 runner 挂 router**

- [ ] **Step 4: 测试 PASS**;Step 5: kb.html 前端改造(Vibe)

行为规格:五个按钮(一键建库/清库重建/灌种子对话/挖知识/补向量化)改 POST `/api/jobs` 拿 job_id → 轮询 `GET /api/jobs/{id}`(1s 间隔)→ 日志窗口滚动展示 log 增量 → status done/failed 收尾(按钮恢复、结果显示);409 时提示「已有作业在跑」。「再跑一次材料清单」按钮**不变**(仍重取 GET /api/kb/materials)。

- [ ] **Step 6: 手动验收(make dev 起全栈,跑一遍五按钮)**;Step 7: dev-notes + commit `feat(ch04): /kb 五作业迁 runner + kb.html 作业化改造`

---

### Task 13: 评估集 50 题(5 桶 × 10)+ 结构校验(数据任务,TDD 例外)

**Files:**
- Create: `evals/rag_eval_set.jsonl`、`evals/validate_rag_eval_set.py`
- Test: 校验脚本本身即验证(TDD 例外:拿标注样例跑一遍)

- [ ] **Step 1: 写校验脚本 `evals/validate_rag_eval_set.py`**

```
断言:
1. 恰 50 行;id 唯一且 = {A01..A10, B01..B10, C01..C10, D01..D10, E01..E10}
2. bucket 五桶各 10;前四桶 expect_refusal=false 且 signals 非空;D 桶 expect_refusal=true 且 signals=[]
3. 信号存在性机械守卫:前四桶每条 signals 至少一条能在 data/knowledge/*.md 全文(去换行拼接)中找到子串(防笔误);
   D 桶每条 query 的关键实词(人工列的 deny 词表)在四文档全文中出现 → 报错(库外题撞库内内容)
4. 打印分桶统计表
```

- [ ] **Step 2: 写 50 题(ground-truth signals 锚定文档标题,已核对四章文档的标题清单)**

以下为评估集全文(逐行 JSONL,直接落盘;signals 是「命中文档 blob 的子串」,blob=category+questions+answer):

```jsonl
{"id": "A01", "bucket": "A_policy", "query": "七天无理由退货要满足什么条件", "signals": ["无理由退货", "适用范围"], "expect_refusal": false}
{"id": "A02", "bucket": "A_policy", "query": "退款多久能到账", "signals": ["退款时效"], "expect_refusal": false}
{"id": "A03", "bucket": "A_policy", "query": "换货需要满足什么条件", "signals": ["换货条件"], "expect_refusal": false}
{"id": "A04", "bucket": "A_policy", "query": "换货运费由谁承担", "signals": ["换货运费", "运费承担"], "expect_refusal": false}
{"id": "A05", "bucket": "A_policy", "query": "商品出现质量问题怎么处理", "signals": ["质量问题与保修", "质量问题"], "expect_refusal": false}
{"id": "A06", "bucket": "A_policy", "query": "运输途中商品破损了怎么办", "signals": ["运输破损处理"], "expect_refusal": false}
{"id": "A07", "bucket": "A_policy", "query": "哪些商品不支持退货", "signals": ["不支持退货的商品"], "expect_refusal": false}
{"id": "A08", "bucket": "A_policy", "query": "预售商品的定金可以退吗", "signals": ["预售与定金"], "expect_refusal": false}
{"id": "A09", "bucket": "A_policy", "query": "退款申请在哪里提交", "signals": ["如何申请退款"], "expect_refusal": false}
{"id": "A10", "bucket": "A_policy", "query": "退款的处理时限是多久", "signals": ["常见问题处理时限", "处理时限"], "expect_refusal": false}
{"id": "B01", "bucket": "B_model", "query": "MH-LP100 这款猫砂盆支持 App 远程监控吗", "signals": ["MH-LP100", "智能猫砂盆 Pro"], "expect_refusal": false}
{"id": "B02", "bucket": "B_model", "query": "智能猫砂盆 Lite 是什么型号,和 Pro 差在哪", "signals": ["MH-LP50", "智能猫砂盆 Lite"], "expect_refusal": false}
{"id": "B03", "bucket": "B_model", "query": "MH-W20 饮水机容量多大", "signals": ["MH-W20", "自动饮水机"], "expect_refusal": false}
{"id": "B04", "bucket": "B_model", "query": "MH-W60 和 MH-W40 两款饮水机有什么区别", "signals": ["MH-W60", "MH-W40"], "expect_refusal": false}
{"id": "B05", "bucket": "B_model", "query": "大型猫爬架 MH-CT30 承重多少", "signals": ["MH-CT30", "大型猫爬架"], "expect_refusal": false}
{"id": "B06", "bucket": "B_model", "query": "恒温加热垫 MH-HP12 恒温多少度", "signals": ["MH-HP12", "恒温加热垫"], "expect_refusal": false}
{"id": "B07", "bucket": "B_model", "query": "MH-HP20 加热垫有几档温度", "signals": ["MH-HP20", "加热垫"], "expect_refusal": false}
{"id": "B08", "bucket": "B_model", "query": "自动喂食器 MH-FD10 和摄像头版 MH-FD30 差别是什么", "signals": ["MH-FD10", "MH-FD30"], "expect_refusal": false}
{"id": "B09", "bucket": "B_model", "query": "MH-CAM1 看护摄像头有夜视功能吗", "signals": ["MH-CAM1"], "expect_refusal": false}
{"id": "B10", "bucket": "B_model", "query": "智能猫砂盆 Max MH-LP200 适合多重的猫", "signals": ["MH-LP200", "智能猫砂盆 Max"], "expect_refusal": false}
{"id": "C01", "bucket": "C_colloquial", "query": "买东西还要另外出运费吗", "signals": ["运费怎么算", "邮费"], "expect_refusal": false}
{"id": "C02", "bucket": "C_colloquial", "query": "几天能到我手上啊", "signals": ["发货时效多久", "发货"], "expect_refusal": false}
{"id": "C03", "bucket": "C_colloquial", "query": "买贵了能退差价不", "signals": ["价格保护", "价格保护怎么申请"], "expect_refusal": false}
{"id": "C04", "bucket": "C_colloquial", "query": "不想要了想退掉咋弄啊", "signals": ["退货政策是什么", "如何申请退款"], "expect_refusal": false}
{"id": "C05", "bucket": "C_colloquial", "query": "能开张票吗,报销要用的", "signals": ["发票如何开具", "发票"], "expect_refusal": false}
{"id": "C06", "bucket": "C_colloquial", "query": "优惠券咋用啊,一脸懵", "signals": ["优惠券和满减怎么用", "优惠券"], "expect_refusal": false}
{"id": "C07", "bucket": "C_colloquial", "query": "我住山里,能给我寄到不", "signals": ["配送范围与偏远地区", "偏远"], "expect_refusal": false}
{"id": "C08", "bucket": "C_colloquial", "query": "积分到底有啥用啊", "signals": ["会员等级与积分规则", "积分"], "expect_refusal": false}
{"id": "C09", "bucket": "C_colloquial", "query": "下单了突然又不想要了咋整", "signals": ["订单可以修改或取消吗", "取消"], "expect_refusal": false}
{"id": "C10", "bucket": "C_colloquial", "query": "机器出毛病了自己能捣鼓修好不", "signals": ["常见故障自查", "维修寄修流程"], "expect_refusal": false}
{"id": "E01", "bucket": "E_multi", "query": "生鲜和普通订单分别满多少包邮,不满收多少", "signals": ["生鲜", "运费怎么算"], "expect_refusal": false}
{"id": "E02", "bucket": "E_multi", "query": "电子发票几天能发到我邮箱,需要填哪些信息", "signals": ["发票如何开具", "3 个工作日"], "expect_refusal": false}
{"id": "E03", "bucket": "E_multi", "query": "质量问题退货和七天无理由退货,运费分别谁出", "signals": ["质量问题与保修", "退换货运费承担"], "expect_refusal": false}
{"id": "E04", "bucket": "E_multi", "query": "偏远地区邮费怎么加,生鲜也加收吗", "signals": ["偏远", "生鲜", "运费"], "expect_refusal": false}
{"id": "E05", "bucket": "E_multi", "query": "会员和普通用户在售后上有什么不同待遇", "signals": ["会员专属售后权益", "会员运费权益"], "expect_refusal": false}
{"id": "E06", "bucket": "E_multi", "query": "饮水机不出水自己怎么排查,还不行怎么寄修", "signals": ["常见故障自查", "维修寄修流程"], "expect_refusal": false}
{"id": "E07", "bucket": "E_multi", "query": "换货和退款分别怎么操作", "signals": ["换货流程怎么走", "如何申请退款"], "expect_refusal": false}
{"id": "E08", "bucket": "E_multi", "query": "猫砂盆 Pro 和 Max 怎么选,差在哪些配置", "signals": ["智能猫砂盆 Pro", "智能猫砂盆 Max"], "expect_refusal": false}
{"id": "E09", "bucket": "E_multi", "query": "投诉之后多久有回应,找不到人工怎么办", "signals": ["常见问题处理时限", "人工客服入口与时间"], "expect_refusal": false}
{"id": "E10", "bucket": "E_multi", "query": "预售定金给退吗,预售一般多久发货", "signals": ["预售与定金", "发货时效多久"], "expect_refusal": false}
{"id": "D01", "bucket": "D_oob", "query": "你们在哪些城市有线下门店", "signals": [], "expect_refusal": true}
{"id": "D02", "bucket": "D_oob", "query": "可以到你们的仓库自提吗", "signals": [], "expect_refusal": true}
{"id": "D03", "bucket": "D_oob", "query": "支持用比特币付款吗", "signals": [], "expect_refusal": true}
{"id": "D04", "bucket": "D_oob", "query": "你们卖手机或者平板吗", "signals": [], "expect_refusal": true}
{"id": "D05", "bucket": "D_oob", "query": "能帮我代写论文吗", "signals": [], "expect_refusal": true}
{"id": "D06", "bucket": "D_oob", "query": "能寄到国外吗,比如新加坡", "signals": [], "expect_refusal": true}
{"id": "D07", "bucket": "D_oob", "query": "旧猫砂盆能以旧换新回收吗", "signals": [], "expect_refusal": true}
{"id": "D08", "bucket": "D_oob", "query": "宠物去世了你们有殡葬服务吗", "signals": [], "expect_refusal": true}
{"id": "D09", "bucket": "D_oob", "query": "摄像头能按月付费租一台吗", "signals": [], "expect_refusal": true}
{"id": "D10", "bucket": "D_oob", "query": "你们公司的总部注册在哪个城市", "signals": [], "expect_refusal": true}
```

D 桶 deny 词表(校验脚本用,已 grep 核实均不在四文档内;注意「海外」在商品FAQ 配送段出现过,不可入表):`门店、自提、比特币、手机、平板、代写、论文、国外、跨境、新加坡、以旧换新、回收、殡葬、租赁、总部`。

- [ ] **Step 3: 跑校验脚本**

```bash
PYTHONIOENCODING=utf-8 uv run python evals/validate_rag_eval_set.py
```

Expected: 50 行结构合法、信号存在性全过。**信号缺失或 deny 词撞库 → 改题不改脚本**,直到全绿。

- [ ] **Step 4: dev-notes + commit `feat(ch04): 50 题评估集——5 桶难度梯度+ground-truth signals+结构校验`**

---

### Task 14: 评估指标纯函数

**Files:**
- Create: `evals/rag_metrics.py`
- Test: `tests/test_rag_metrics.py`

- [ ] **Step 1: 写失败测试(手算期望值钉死)**

```python
"""指标纯函数:MRR / Recall@5 / 证据覆盖度 / 答案覆盖度 / 拒答判定。"""

def test_mrr_first_hit_rank_reciprocal():
    # 两题:[命中@1, 未命中] → (1/1 + 0)/2 = 0.5
def test_mrr_no_hit_is_zero():
def test_recall_at5_partial_signals():
    # 3 signals 命中 2 → 2/3;多题取均值
def test_evidence_coverage_all_signals_required():
    # 两题:全 signals 进 top-K 的题占比(K=最终列表深)
def test_answer_coverage():
    # 40 题中 35 个实质回答 → 0.875;拒答标记不算
def test_is_refusal_marker():
    # "【无法回答】..." → True;"正常回答" → False
def test_oob_refusal_rate():
    # 10 题 8 拒 → 0.8
```

- [ ] **Step 2: 确认失败**;Step 3: 实现

```python
"""评估指标(ch04):全部纯函数,无 IO。命中判定沿用 ch03 惯例:
chunk 的 category+section_path+questions 拼串包含 signal 即命中。"""

def chunk_blob(row) -> str: ...            # f"{category} {section_path or ''} {questions}"
def first_hit_rank(blob_by_rank: list[str], signals: list[str]) -> int:   # 1-based, 0=未命中
def mrr(cases: list[tuple[list[str], list[str]]]) -> float               # (ranked_blobs, signals)
def recall_at_k(ranked_blobs, signals, k: int = 5) -> float
def evidence_coverage(ranked_blobs, signals, k: int = 10) -> float       # 全 signals ∈ top-k → 1 else 0(单题)
def bucket_mrr/recall/coverage(...) -> float                              # 对题均值
def is_refusal(text: str) -> bool                                         # startswith("【无法回答】")
def answer_coverage(answers: list[str]) -> float
def oob_refusal_rate(answers: list[str]) -> float
```

- [ ] **Step 4: 测试 PASS**;Step 5: dev-notes + commit `feat(ch04): 评估指标纯函数——MRR/Recall@5/证据覆盖度/覆盖度/拒答率`

---

### Task 15: 忠实度裁判 prompt + 解析(TDD 例外:标注样例验证)

**Files:**
- Create: `app/prompts/rag_judge.py`、`evals/rag_judge_client.py`
- Test: `tests/test_rag_judge_parse.py`(解析单测)+ 标注样例跑通(Step 4)

- [ ] **Step 1: 写失败测试(解析)**

```python
"""裁判输出解析:{verdict, reason};容忍代码围栏;verdict 只认 faithful/hallucination。"""
def test_parse_verdict_and_reason(): ...
def test_parse_code_fence(): ...
def test_garbage_raises(): ...
```

- [ ] **Step 2: prompt 落稿 `app/prompts/rag_judge.py`**

```python
FAITHFULNESS_JUDGE_SYSTEM_PROMPT = """你是 RAG 答案的忠实度裁判。给定【用户问题】【证据列表】【待判答案】,判断答案是否忠实于证据。

判定标准(从严):
1. hallucination:答案包含证据不支持的具体事实陈述(数字、时限、金额、型号参数、流程步骤),或与证据矛盾
2. faithful:答案的所有具体事实都能在证据中找到出处;对证据的概括、转述、同义改写不算编造
3. 证据不足以支撑答案中的具体断言时,判 hallucination,不要因为「可能别处有」而放过

只输出 JSON:{"verdict": "faithful"或"hallucination", "reason": "一句话,编在哪一句/为何忠实"}"""
```

- [ ] **Step 3: `evals/rag_judge_client.py`:judge_answer(judge_llm, query, evidences, answer) -> dict(解析+异常上抛,半份语义由 T16 兜)**

- [ ] **Step 4: 标注样例验证(TDD 例外)**

```bash
env -u http_proxy -u https_proxy PYTHONIOENCODING=utf-8 uv run python - <<'EOF'
# 三组手标样例走真裁判:①编造(答案含证据没有的「7 个工作日」)→ hallucination
# ②忠实(答案逐句来自证据)→ faithful ③概括转述 → faithful
EOF
```

3/3 符合预期才进下一步;偏了改 prompt 措辞再跑。

- [ ] **Step 5: dev-notes + commit `feat(ch04): 忠实度裁判——prompt+解析+标注样例 3/3`**

---

### Task 16: run_rag_eval.py——检索段/生成段/裁判/落表/产物(半份语义)

**Files:**
- Create: `evals/run_rag_eval.py`、`app/core/artifact.py`
- Modify: `app/core/jobs.py` 的默认注册表工厂(接通 eval-rag)
- Test: `tests/test_rag_eval_artifact.py`(present/半份/原子写)+ `tests/test_jobs_runner.py`(eval-rag 注册)

- [ ] **Step 1: 写失败测试(artifact 助手)**

```python
"""rag_eval.json 唯一真相助手:原子写/缺失/坏 JSON→present=False;generation=null 是合法半份。"""
def test_load_missing_returns_not_present(tmp_path): ...
def test_load_corrupt_json_returns_not_present(tmp_path):   # 写半个 "{"
def test_atomic_write_no_partial_file(tmp_path):            # 写后目录无 .tmp 残留
def test_load_partial_artifact_flags_generation_null(tmp_path):  # generation=null → present=True
```

- [ ] **Step 2: 实现 `app/core/artifact.py`**

```python
"""评估产物唯一真相:data/rag_eval.json。评估脚本写,API 只读;原子写防半截文件。

present 语义:文件缺失或 JSON 解析失败 → present=False(API 回 hint,页面「去跑一次」);
generation=null 是合法半份(裁判上游挂),present=True + 生成段「本次未完成」。
"""
RAG_EVAL_PATH = Path("data/rag_eval.json")

def load_rag_eval(path: Path = RAG_EVAL_PATH) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"present": False, "hint": "评估产物不存在或已损坏,先跑一次:make eval-rag"}
    return {"present": True, **data}

def write_rag_eval_atomic(data: dict, path: Path = RAG_EVAL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
```

- [ ] **Step 3: 实现 `evals/run_rag_eval.py`**

(文件头带 `sys.path.insert(0, str(Path(__file__).resolve().parents[1]))`——`uv run python evals/run_rag_eval.py` 能 import `app.*` 的既有套路,照抄 run_retrieval_eval.py。)

主流程(async main(session_factory=None):

```
0. deps:settings/engine/session_factory 缺省自建;embedder/reranker/store 缺省构造
   judge = get_chat_model(settings, temperature=0, model=settings.judge_model or settings.llm_model)
   rewriter = get_chat_model(settings, temperature=0)
1. cases = load evals/rag_eval_set.jsonl(50 题)
2. 检索段:answerable 40 题 × 4 策略
   每题:vector=embed(query 原话);dense/bm25/hybrid 直调 retrieve;hybrid_rerank 走
   retrieve_with_rerank(候选→rerank(query 原话, chunk texts)→top10)
   回查 MySQL → blobs → mrr/recall5/evidence_coverage 按策略×桶聚合
3. 生成段(try 包住整体,异常 → generation=None + 日志,直接跳到产物落盘):
   a. 四策略答案覆盖度:40 题 × 4 策略,证据块+指令直接喂 rewriter
      (绕过 function-calling,喂的就是该策略检索 Top-10;指令含引用角标与【无法回答】规则,与 System Prompt 同源措辞)
   b. 上线管线:改写(rewriter LLM)→ hybrid_rerank 检索 → 生成,50 题全跑
   c. 忠实度:40 可答题逐条 judge_answer;D_oob 只算拒答率
   d. faithfulness_cases:verdict==hallucination → FaithCasesRepo.upsert_case(
      eval_id=..., bucket=..., query=..., strategy="hybrid_rerank", answer=..., reason=...,
      citations=该题 Top-10 证据全集, judge_model=...)
      # 全 keyword:T3 实现为 keyword-only 签名(评审修正,位置参数调用会 TypeError);
      # 另注:ORM 行对象 update 后 last_seen_at/resolved_at 属性过期,同 session 直读需 refresh——
      # T16 只用返回的 (id, recurred),不读 ORM 属性
4. 产物:meta(题数/chunk_count/embed/rerank/judge/finished_at)+ retrieval + generation + kpis
   → write_rag_eval_atomic;终端打印分桶摘要表
```

kpis 计算进产物(页面不重算):best_mrr/max 策略、colloquial_mrr_gain=hybrid_rerank−dense@C、answer_coverage=上线管线、oob_refusal_rate。

- [ ] **Step 4: 接通作业注册表**:`"eval-rag": lambda p: main(session_factory=session_factory)`;`tests/test_jobs_runner.py` 加注册断言(names 含 eval-rag)。

- [ ] **Step 5: 冒烟(真栈)**

```bash
docker compose up -d && uv run python -m app.jobs.build_knowledge --rebuild
env -u http_proxy -u https_proxy PYTHONIOENCODING=utf-8 uv run python evals/run_rag_eval.py
```

Expected: 终端分桶摘要表出数;`data/rag_eval.json` 落盘且 kpis 齐全。跑不动(网络/额度)如实记录,验收留 T20。

- [ ] **Step 6: dev-notes + commit `feat(ch04): 评估主程序——四策略检索段/生成段/裁判/faith_cases/产物原子写`**

---

### Task 17: /api/rag-eval——只读产物 + 台账分页/处置

**Files:**
- Create: `app/api/routes_rag_eval.py`
- Modify: `app/main.py`(挂 router,生产形态)
- Test: `tests/test_rag_eval_api.py`

- [ ] **Step 1: 写失败测试**

```python
"""GET /api/rag-eval 只读不重算;缺失/坏 JSON → present=false+hint;半份 → present=true。
faith-cases 列表/处置;resolution 空串 422。"""
async def test_report_present_false_when_missing(...): ...
async def test_report_returns_artifact_verbatim(...):     # 预置产物文件 → 响应体 == 文件内容(present 包装)
async def test_report_partial_generation(...):            # generation=null → present=true,generation 为 null
async def test_faith_cases_pagination_and_status_filter(...)   # integration
async def test_resolve_requires_nonempty_resolution(...)       # 422
async def test_resolve_unknown_id_404(...)                     # integration
```

- [ ] **Step 2: 确认失败**;Step 3: 实现

```python
def create_rag_eval_router(session_factory, settings) -> APIRouter:
    router = APIRouter(prefix="/api/rag-eval")

    @router.get("")
    async def report():
        return load_rag_eval()          # 只读;任何指标不在 web 层重算(不变量)

    @router.get("/faith-cases")
    async def faith_cases(status: str | None = None, page: int = 1, page_size: int = 10):
        async with session_factory() as s:
            repo = FaithCasesRepo(s)
            rows, total = await repo.list_page(status=status, page=max(page, 1),
                                               page_size=max(1, min(page_size, 50)))
            # page_size 双侧夹紧:负值会编出 LIMIT -10,-5 → MySQL 1064 → 500(T3 评审修正)
            stats = await repo.stats()
        return {"total": total, "page": page, "page_size": page_size, "stats": stats,
                "items": [{...行字段+citations 原样...} for r in rows]}

    class ResolveIn(BaseModel):
        status: Literal["已解决", "无需解决"]
        resolution: str

    @router.post("/faith-cases/{case_id}/resolve")
    async def resolve(case_id: int, body: ResolveIn):
        if not body.resolution.strip():
            raise HTTPException(422, "处置说明必填:标已解决要写清怎么解决的,标无需解决要写清为什么不用改")
        async with session_factory() as s:
            ok = await FaithCasesRepo(s).set_resolution(case_id, body.status, body.resolution.strip())
        if not ok:
            raise HTTPException(404, f"未知个案: {case_id}")
        return {"ok": True}
    return router
```

- [ ] **Step 4: 测试 PASS**;Step 5: dev-notes + commit `feat(ch04): /api/rag-eval——只读产物端点+台账分页处置`

---

### Task 18: /rag-eval 报告页(Vibe)

**Files:**
- Create: `app/static/rag_eval.html`
- Modify: `app/main.py`(`/rag-eval` FileResponse 路由)

**Vibe Coding 例外:不写前端测试,行为规格 + 手动验收点,与用户对效果迭代。**

- [ ] **Step 1: 页面骨架(单文件自包含,风格同 kb.html 像素语汇)**

七块,全部数据来自 `GET /api/rag-eval` 一次取数:

```
1. 报告头:present=false → 全页「去跑一次」卡片(作业名 eval-rag 提示 + 跑一次按钮走 T19 的重跑逻辑)
   present=true → 评估集题数/知识库块数/嵌入模型/重排模型/裁判模型/上次跑时间
2. 四 KPI 卡:best_mrr(+策略名)/colloquial_mrr_gain/answer_coverage/oob_refusal_rate
3. 检索质量:四策略×四桶分组柱状(MRR/Recall@5/证据覆盖度三指标 tab 切换,SVG 手绘);
   每指标下一句读图(模板:「{策略} 在 {桶} 桶 {指标} 领先(±X.XX)」类,由数据算一句话)
4. 生成质量:四策略答案覆盖度柱状;上线管线四桶忠实度柱状;库外拒答率 SVG 圆环;
   generation=null → 该区整块灰化标「本次未完成」,检索区照常
5. 完整数据:策略×桶 MRR/Recall@5/证据覆盖度汇总表(总体 MRR 最佳行底色);
   faithfulness_cases 折叠列表(问题/生成答案/裁判理由逐条展开)
6. 编造个案台账:顶部本轮裁判判出率(=len(cases)/40)与本轮人工确认幻觉率
   (=本轮 cases 中 status=已解决 的 eval_id 数/len(cases),数据来自 faith-cases stats 与本轮 eval_id 集合交叉);
   台账累计行(total_seen/total_cases/各状态数);
   状态页签(未解决/已解决/无需解决)+ 分页;每条展开:问题/答案/理由/Top-K 证据全集
   (答案引用的 n 高亮,依据 citations 内 n 与答案文本 [n] 匹配)/seen_count/「已解决」「无需解决」按钮
   → POST resolve(resolution 弹输入框必填)→ 刷新列表
7. 就地重跑:「重跑 RAG 评估」按钮 → confirm 二次确认(分钟级重活)→ POST /api/jobs {name:"eval-rag"}
   → 轮询 job 日志窗口 → done 后自动重新 GET /api/rag-eval 刷新全页;409 提示已有作业在跑
```

- [ ] **Step 2: 手动验收:** make dev → 无产物先看「去跑一次」→ make eval-rag → 刷新看七块 → 手工 UPDATE 一条 faith_cases 状态看台账流转 → 页面点重跑看日志窗口与自动刷新。

- [ ] **Step 3: dev-notes + commit `feat(ch04): /rag-eval 报告页——七块只读渲染+台账处置+就地重跑(Vibe)`**

---

### Task 19: 聊天页——引用角标弹层 + 👍/👎 反馈锁存(Vibe)

**Files:**
- Modify: `app/static/index.html`

**Vibe Coding 例外,行为规格:**

- [ ] **Step 1: sources 事件捕获与角标渲染**

```
- SSE 收到 {"type":"sources","items":[...]} → 存到「当前这条助手消息」的证据表(消息 id 关联)
- 流式期间 [n] 按普通文本滚出;done 帧后对该消息正文做一次渲染:
  [n] 替换为可点角标 <sup>(样式:上标数字、下划线虚线、hover 变色)
- 点角标 → 弹层(气泡卡)显示:section_path(章节路径)+ question + answer 原文 + category;
  无该 n 的证据(模型引错序号)→ 弹层显示「该引用序号不存在」(防御)
- 【无法回答】前缀 → 该消息加拒答样式(如左侧橙条 + 标签「已记录待补知识」)
```

- [ ] **Step 2: 满意度反馈**

```
- 每条助手消息左下角 👍 / 👎 两个按钮(默认灰)
- 点击任一 → 该按钮点亮(选中态样式)、其余禁用、旁边显示「已反馈」、整组一次性锁定(再点无效)
- 纯前端 state(内存),刷新即失——为数据飞轮留入口,本章不落库
- 拒答消息同样有反馈组(用户可对拒答表态)
```

- [ ] **Step 3: 手动验收:** 问「MH-LP100 支持远程监控吗」→ 角标可点、弹层见原文与章节路径;问「你们公司总部在哪」→ 拒答样式;任一消息点 👍 → 点亮+「已反馈」+锁定。

- [ ] **Step 4: dev-notes + commit `feat(ch04): 聊天页引用角标弹层+满意度反馈锁存(Vibe)`**

---

### Task 20: 全量验收 + README runbook + 终审

**Files:**
- Modify: `README.md`(ch04 段:启动前置/rebuild 提示/评估跑法/rag-eval 页/故障排查)
- 全仓测试 + 四条验收逐条取证

- [ ] **Step 1: 全量测试**

```bash
uv run pytest -q                     # 含集成(compose 起着)
uv run pytest -m "not integration" -q
```

Expected: 全绿;skip 仅因服务未起时如实记录。

- [ ] **Step 2: 验收 1——四策略报告出数字**

`make eval-rag` → 终端摘要表 + `data/rag_eval.json` + `/rag-eval` 页面数字一致(逐块核对)。

- [ ] **Step 3: 验收 2——型号问题 BM25 命中**

`/kb` 检索自测(或评估产物 B_model 桶 bm25 列 MRR>0)+ curl 单查:MH-LP100 问法 bm25 路 top1 命中规格手册块。

- [ ] **Step 4: 验收 3——引用可溯源**

聊天页问「退货运费谁出」→ 回答带 [n] → 点角标见来源原文+章节路径;SSE 抓 sources 帧取证。

- [ ] **Step 5: 验收 4——库外拒答 + 入池**

聊天页问「你们卖手机吗」→ 「【无法回答】」明确拒答;`SELECT * FROM low_confidence_questions ORDER BY id DESC LIMIT 3` 见该原话(source=self_check 或 retrieval_low_conf);评估 D_oob 拒答率 + 池内行数核对。

- [ ] **Step 6: README ch04 段 + dev-notes 阶段落稿 + commit**

---

## 任务依赖图

```
T1 基建 ─┬→ T2 低置信池 ─┬→ T9 query_faq v2 ─→ T10 ChatService ─→ T19 聊天页(Vibe)
          ├→ T3 台账 repo ─────────────────────┐
          ├→ T4 重排客户端 ─┬→ T6 检索器 ─→ T9  │
          └→ T5 Milvus v2 ──┘                  │
T7 改写 ──────────────────────────→ T9         │
T8 Prompt 替换 ──→ T10                          │
T11 runner ─→ T12 kb 迁移 ──────────────────────┤
T13 评估集 ─┬→ T16 run_rag_eval ←─ T14 指标 ────┤
             └→ T15 裁判 ──────┘               │
T16 ─→ T17 /api/rag-eval ─→ T18 rag-eval 页(Vibe)
T17/T16 ──────────────────────→ T20 终审
```

并行-friendly:T2/T3/T4/T5/T7/T8/T11/T13/T14 互相独立,可两路并进。

## 风险与止损点(执行中遇到即停,不自行换方案)

1. T5 集成测试若「sparse 路喂原始文本」不成立(chinese analyzer 不吞 `MH-LP100` 或 BM25 检索形态不同)→ 停下问用户
2. T4 冒烟若 `/v1/rerank` 响应字段与假设不符 → 停下问用户
3. T16 真跑若裁判判定与标注样例大面积相悖(改 prompt 两轮仍偏)→ 停下问用户
4. 任一任务与 ch03 行为回归冲突(如 tool eval 翻红)→ 查清因果再动,不明即停
