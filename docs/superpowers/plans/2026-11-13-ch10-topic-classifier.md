# ch10 多标签主题分类器(RoBERTa-wwm-ext)Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把飞轮攒下的低置信度问题按 17 类主题批量归类:灌池 → 语料四步 → RoBERTa-wwm-ext 全参微调 → 测试集评测 → ONNX 轻服务 → 旁路批处理落 `topic_classifications` → `/topics` 主题分布页。

**Architecture:** 权威类目表单源在 `app/core/taxonomy.py`;语料/训练/评测/导出/批处理全在 `scripts/ch10/` 脚本流水线,每步落盘;推理服务只依赖 onnxruntime + tokenizers;Web 面只加一个只读分布 API 与一个静态页。重依赖只进 uv `ml` 依赖组。

**Tech Stack:** `hfl/chinese-roberta-wwm-ext` + transformers 5.x `Trainer`、PyTorch 2.9.1+cu126、scikit-learn、ONNX(opset 17)+ onnxruntime + tokenizers、FastAPI、SQLAlchemy 2.0 async、uv 依赖组。

**Spec:** `docs/superpowers/specs/2026-11-13-ch10-topic-classifier-design.md`

## Global Constraints

- 技术选型定死:RoBERTa-wwm-ext 全参微调(不用 LoRA);ONNX + onnxruntime 推理服务;实现中发现走不通,停下来问用户,不许自行换方案。
- ML 重依赖只进 `[dependency-groups] ml`;主 `[project] dependencies` 零改动。ML 脚本一律 `uv run --group ml python ...`。
- 权威类目表只有 `app/core/taxonomy.py` 一份;任何文件不得手抄 17 类名。
- 外部模型/框架 API(FastAPI、SQLAlchemy、transformers、torch.onnx、onnxruntime、uv)先用 Context7 查最新文档再写;版本以本机锁定的为准。
- 面向人看的 JSON 一律 `ensure_ascii=False`;产物原子写(`.tmp` + `replace`)。
- 数据/模型产物不进 git:`/data/ch10/model/`、`/data/ch10/onnx/`、`/data/ch10/checkpoints/`、`/data/ch10/corpus_*.jsonl`、`/data/ch10/dataset/`;`golden_samples.jsonl`、`label_overrides.jsonl`、`reports/` 进 git。
- 训练/导出脚本 `os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")`;真跑外部服务的命令加 `NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8` 前缀(Git Bash)或先 `$env:NO_PROXY='*'`(PowerShell)。
- 测试命令:`uv run pytest -q`(全量);每任务结束全量零回归再 commit。集成测试会清飞轮表,跑完执行 `uv run python -m app.jobs.build_knowledge --rebuild` 恢复 43:43。
- `topic_classifications` 有 FK → `low_confidence_questions`;所有清池 fixture 必须先 `DELETE FROM topic_classifications`。
- 过程留痕:每任务完成即在 `dev-notes/ch10.md` 追记四样(用户原话 / 关键产出 / 纠偏 / 翻车),不许收尾补记。
- 所有 commit 消息结尾附 `Co-Authored-By: Claude Code <noreply@anthropic.com>`。
- 前端(Task 16)走 Vibe Coding,不套 brainstorm / TDD / code review,由主会话与用户直接迭代。

## Review Focus

1. **推理服务不在线**:`classify_pool` 必须非零退出、不写半批;`/topics` 页与聊天主链路完全不受影响。
2. **服务返回条数与请求不等**:`zip(strict=True)` 当场炸,绝不写错位标签。
3. **重跑 `classify_pool`**:已归类行不再捞,唯一键兜底,不产生重复行。
4. **ONNX 与 torch 预测不一致**:导出脚本失败并落 `export_report.json`,不把不一致模型拿去服务。
5. **池行三路文本全空**:跳过并在 `classify_run.json` 记 skipped,不把空串喂模型。
6. **数据集泄漏**:训练/验证/测试文本交集必须为 0,`build_dataset` 硬闸失败即停。
7. **类目名漂移**:服务、API、页面全部从 `taxonomy.py` 取;测试钉死 17 类顺序。

---

### Task 1: 权威类目表

**Files:**
- Create: `app/core/taxonomy.py`
- Test: `tests/test_taxonomy.py`

**Interfaces:**
- Produces:
  - `TopicClass(name: str, boundary: str, examples: tuple[str, ...])`(frozen dataclass)
  - `TOPIC_CLASSES: tuple[TopicClass, ...]`(17 个,顺序即 label id)
  - `TOPIC_NAMES: tuple[str, ...]`、`LABEL2ID: dict[str,int]`、`ID2LABEL: dict[int,str]`、`NUM_CLASSES: int`
  - `terminology_table() -> str`(每行 `- 类目:边界说明(示例:a、b、c)`)

- [ ] **Step 1: 写失败测试**

`tests/test_taxonomy.py`:

```python
from app.core.taxonomy import (ID2LABEL, LABEL2ID, NUM_CLASSES, TOPIC_CLASSES,
                               TOPIC_NAMES, terminology_table)

EXPECTED = ("退换货", "物流", "尺码", "发票", "质量问题", "运费", "优惠活动", "价保",
            "支付", "订单修改", "库存补货", "商品信息", "保修维修", "账号",
            "会员积分", "评价", "其他")

def test_seventeen_classes_in_canonical_order():
    assert TOPIC_NAMES == EXPECTED
    assert NUM_CLASSES == 17

def test_ids_roundtrip():
    assert {LABEL2ID[n] for n in TOPIC_NAMES} == set(range(17))
    assert all(ID2LABEL[LABEL2ID[n]] == n for n in TOPIC_NAMES)

def test_every_class_has_boundary_and_examples():
    for c in TOPIC_CLASSES:
        assert c.boundary.strip()
        assert len(c.examples) >= 2

def test_near_neighbour_boundaries_are_explicit():
    t = terminology_table()
    assert "修归保修维修" in t and "退归退换货" in t
    assert "运费管钱" in t and "物流管货" in t
    assert "价保是补差价" in t and "优惠活动是券和满减" in t

def test_terminology_table_lists_all_names():
    t = terminology_table()
    assert t.count("\n") + 1 == 17
    for name in TOPIC_NAMES:
        assert f"- {name}:" in t
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_taxonomy.py -q`
Expected: FAIL(`ModuleNotFoundError: app.core.taxonomy`)

- [ ] **Step 3: 实现 `app/core/taxonomy.py`**

模块 docstring 写明「全系统唯一一份 17 类权威表;数据处理、预标、训练、推理、评测、前端都 import 这里」。`TOPIC_CLASSES` 逐条(名称 / boundary / examples 原样照抄,不得改写):

| # | name | boundary | examples |
|---|---|---|---|
| 1 | 退换货 | 退货、换货、退款怎么办;修归保修维修,退归这里 | 退货、退款、想退了、七天无理由还能退不 |
| 2 | 物流 | 包裹到哪了、多久到、发货进度;运费管钱,物流管货 | 快递到哪了、什么时候发货、怎么还不动、海外直邮 |
| 3 | 尺码 | 大小、码数合不合适 | 买大了、尺寸多大、偏码吗、适合几斤的猫 |
| 4 | 发票 | 开票、抬头、报销凭证 | 开发票、抬头开错了、能开专票吗、合并开票 |
| 5 | 质量问题 | 商品本身的毛病 | 开胶、破了个洞、有瑕疵、电机坏了 |
| 6 | 运费 | 运费谁出、运费险理赔;运费管钱,物流管货 | 包邮吗、退货运费谁承担、运费险怎么赔 |
| 7 | 优惠活动 | 券和活动怎么用、能不能叠;价保是补差价、优惠活动是券和满减 | 优惠券、满减、活动价、能叠加用吗 |
| 8 | 价保 | 买完降价了补不补差价;价保是补差价、优惠活动是券和满减 | 刚买就降价了、能补差价吗、保价期多久 |
| 9 | 支付 | 付款环节出的问题 | 付不了款、花呗分期、扣了两次钱、货到付款 |
| 10 | 订单修改 | 下单之后改信息、取消订单 | 改地址、改电话号码、订单还能取消吗 |
| 11 | 库存补货 | 有没有货、什么时候补 | 有货吗、断货了、什么时候补货、有现货吗 |
| 12 | 商品信息 | 材质、功能、用法 | 什么材质、怎么洗、怎么保存、怎么选 |
| 13 | 保修维修 | 保修期限、维修换新;修归保修维修,退归退换货 | 保修多久、坏了能修吗、能换新吗 |
| 14 | 账号 | 登录、绑定、账号安全 | 登录不上、忘了密码、换绑手机号、注销账号 |
| 15 | 会员积分 | 会员权益、积分怎么用 | 积分怎么用、会员几级、积分能抵钱吗 |
| 16 | 评价 | 评价、晒单的规则 | 评价怎么改、追评在哪写、晒单有奖励吗 |
| 17 | 其他 | 上面都对不上的,先兜底 | 转人工、客服几点上班、闲聊 |

`TOPIC_NAMES` / `LABEL2ID` / `ID2LABEL` / `NUM_CLASSES` 由 `TOPIC_CLASSES` 推导;`terminology_table()` 用换行拼接。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_taxonomy.py -q`
Expected: PASS(5 passed)

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/core/taxonomy.py tests/test_taxonomy.py dev-notes/ch10.md
git commit -m "feat(ch10): 17 类权威主题类目表与单源契约"
```

---

### Task 2: 归类结果表 ORM 与仓储

**Files:**
- Modify: `app/db/models.py`(文件末尾追加 `TopicClassificationORM`;模块 docstring 的 DDL 清单加 `sql/ch10.sql`)
- Create: `app/repositories/topic_classifications.py`
- Modify: 五个清池 fixture(见 Step 3)
- Test: `tests/test_ch10_topics_repo.py`

**Interfaces:**
- Consumes: `app.db.models.Base`、`app.repositories.low_confidence.LowConfidenceRepo`(既有)
- Produces:
  - `TopicClassificationORM.__tablename__ == "topic_classifications"`;列 `id / question_id / labels / classified_at`
  - `TopicClassificationsRepo(session)`:
    - `insert_many(rows: list[dict]) -> int` —— `rows = [{"question_id": int, "labels": list[str]}]`;单事务;先查已存在的 `question_id` 并跳过,返回实际插入条数
    - `list_unclassified(limit: int = 500) -> list[dict]` —— `[{"question_id": int, "text": str}]`,文本三级回退,`question_id` 升序
    - `list_all_with_text() -> list[dict]` —— `[{"question_id","labels","text","classified_at"}]`
    - `count() -> int`、`latest_classified_at() -> datetime | None`

- [ ] **Step 1: 应用 DDL 并写失败测试**

```bash
docker exec -i cs-ch02-mysql mysql --force -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service < sql/ch10.sql
```

`tests/test_ch10_topics_repo.py`(全文件 `pytestmark = pytest.mark.integration`):

```python
import pytest
import sqlalchemy as sa
from sqlalchemy import text

from app.db.models import LowConfidenceQuestionORM, TopicClassificationORM
from app.repositories.low_confidence import LowConfidenceRepo
from app.repositories.review_queue import ReviewQueueRepo
from app.repositories.topic_classifications import TopicClassificationsRepo

pytestmark = pytest.mark.integration

@pytest.fixture
async def clean_ch10_tables(session_factory):
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.execute(text("DELETE FROM review_queue"))
        await s.commit()
    yield session_factory

async def _seed(factory, raw="原话", original=None):
    async with factory() as s:
        return await LowConfidenceRepo(s).insert(
            conversation_id=None, raw_question=raw, source="self_check",
            reason="证据不足", original_question=original)

async def test_insert_many_and_count(clean_ch10_tables):
    q1 = await _seed(clean_ch10_tables)
    q2 = await _seed(clean_ch10_tables)
    async with clean_ch10_tables() as s:
        repo = TopicClassificationsRepo(s)
        assert await repo.insert_many([
            {"question_id": q1, "labels": ["尺码", "退换货"]},
            {"question_id": q2, "labels": ["物流"]},
        ]) == 2
        assert await repo.count() == 2
        assert await repo.latest_classified_at() is not None

async def test_insert_many_skips_existing(clean_ch10_tables):
    q1 = await _seed(clean_ch10_tables)
    async with clean_ch10_tables() as s:
        repo = TopicClassificationsRepo(s)
        assert await repo.insert_many([{"question_id": q1, "labels": ["物流"]}]) == 1
        assert await repo.insert_many([{"question_id": q1, "labels": ["支付"]}]) == 0
        row = (await s.execute(sa.select(TopicClassificationORM))).scalar_one()
    assert row.labels == ["物流"]      # 不覆盖已归类结果

async def test_list_unclassified_uses_three_level_fallback(clean_ch10_tables):
    q_raw = await _seed(clean_ch10_tables, raw="检索问法")
    q_original = await _seed(clean_ch10_tables, raw="检索问法2", original="用户原话")
    async with clean_ch10_tables() as s:
        rid = await ReviewQueueRepo(s).create(normalized_question="标准化问法",
                                              ai_suggested_answer=None)
        await LowConfidenceRepo(s).set_matched(q_original, rid)
    async with clean_ch10_tables() as s:
        rows = await TopicClassificationsRepo(s).list_unclassified(limit=10)
    texts = {r["question_id"]: r["text"] for r in rows}
    assert texts[q_raw] == "检索问法"
    assert texts[q_original] == "标准化问法"

async def test_list_unclassified_excludes_classified(clean_ch10_tables):
    q1 = await _seed(clean_ch10_tables)
    q2 = await _seed(clean_ch10_tables)
    async with clean_ch10_tables() as s:
        await TopicClassificationsRepo(s).insert_many([{"question_id": q1, "labels": ["物流"]}])
    async with clean_ch10_tables() as s:
        rows = await TopicClassificationsRepo(s).list_unclassified(limit=10)
    assert [r["question_id"] for r in rows] == [q2]

async def test_list_all_with_text_returns_labels_and_text(clean_ch10_tables):
    q1 = await _seed(clean_ch10_tables, raw="检索问法", original="买大了想退")
    async with clean_ch10_tables() as s:
        await TopicClassificationsRepo(s).insert_many(
            [{"question_id": q1, "labels": ["尺码", "退换货"]}])
    async with clean_ch10_tables() as s:
        rows = await TopicClassificationsRepo(s).list_all_with_text()
    assert rows[0]["labels"] == ["尺码", "退换货"]
    assert rows[0]["text"] == "买大了想退"
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_ch10_topics_repo.py -q`
Expected: FAIL(`ImportError: TopicClassificationsRepo`)

- [ ] **Step 3: 实现 ORM、仓储与 fixture 清理顺序**

ORM 严格对齐 `sql/ch10.sql`:

```python
class TopicClassificationORM(Base):
    __tablename__ = "topic_classifications"
    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    question_id: Mapped[int] = mapped_column(
        BIGINT(unsigned=True), ForeignKey("low_confidence_questions.id"), unique=True)
    labels: Mapped[list] = mapped_column(JSON)
    classified_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
```

`insert_many` 先 `select(TopicClassificationORM.question_id).where(...in_(ids))` 过滤掉已存在的,再 `add_all` + 单次 `commit()`。`list_unclassified` 用 `outerjoin(TopicClassificationORM, ...).outerjoin(ReviewQueueORM, ReviewQueueORM.id == LowConfidenceQuestionORM.matched_review_id)`,文本用 `func.coalesce(ReviewQueueORM.normalized_question, LowConfidenceQuestionORM.original_question, LowConfidenceQuestionORM.raw_question)`,`where(TopicClassificationORM.id.is_(None))`,过滤 `text != ""`。`list_all_with_text` 同款 join 取文本。

同时给以下五个 fixture 的第一条 DELETE 前加 `DELETE FROM topic_classifications`:
`tests/test_ch09_repos.py`(`clean_ch09_tables`)、`tests/test_feedback_api.py`、`tests/test_flywheel.py`、`tests/test_low_confidence_repo.py`、`tests/test_review_api.py`。

`tests/test_orm_models.py` 增一例:`test_topic_classification_columns_match_ddl`(列集 `{"id","question_id","labels","classified_at"}`、`question_id` unique)。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_ch10_topics_repo.py tests/test_orm_models.py -q`
Expected: PASS(5 + 既有全绿)

- [ ] **Step 5: 全量回归 + 恢复知识库**

Run: `uv run pytest -q`
Expected: 全绿零回归

```bash
uv run python -m app.jobs.build_knowledge --rebuild
```

- [ ] **Step 6: 追记 dev-notes 并提交**

```bash
git add app/db/models.py app/repositories/topic_classifications.py tests/test_ch10_topics_repo.py tests/test_orm_models.py tests/test_ch09_repos.py tests/test_feedback_api.py tests/test_flywheel.py tests/test_low_confidence_repo.py tests/test_review_api.py dev-notes/ch10.md
git commit -m "feat(ch10): topic_classifications ORM/仓储与测试清表顺序"
```

---

### Task 3: 语料纯函数(脱敏 / 去重 / 分层划分)

**Files:**
- Create: `scripts/__init__.py`(空)、`scripts/ch10/__init__.py`(空)
- Create: `scripts/ch10/corpus_lib.py`
- Test: `tests/test_ch10_corpus_lib.py`

**Interfaces:**
- Produces:
  - `desensitize(text: str) -> str` —— 手机号 → `[手机号]`,≥10 位连续数字 → `[单号]`,微信/QQ 号 → 前缀 + `[账号]`;商品型号(字母开头,如 `MH-LP100`)不受影响
  - `dedupe(samples: list[dict]) -> list[dict]` —— 按 `text.strip()` 去重保序
  - `split_dataset(samples: list[dict], seed: int = 42) -> tuple[list, list, list]` —— 80/10/10 分层;按标签组合分层,组合 <10 条并进其 label id 最小标签的单标签层;层内 <3 条全给训练集;返回 `(train, val, test)`
  - `assert_no_leak(train, val, test) -> None` —— 三份文本两两交集非空即 `raise ValueError`

- [ ] **Step 1: 写失败测试**

`tests/test_ch10_corpus_lib.py`:

```python
from app.core.taxonomy import TOPIC_NAMES
from scripts.ch10.corpus_lib import assert_no_leak, dedupe, desensitize, split_dataset

def test_desensitize_masks_phone_and_order_and_wx():
    assert desensitize("我手机13812345678,订单号2026111200012345") == \
        "我手机[手机号],订单号[单号]"
    assert desensitize("加我微信:abc_12345") == "加我微信[账号]"
    assert desensitize("MH-LP100 怎么清洗") == "MH-LP100 怎么清洗"

def test_desensitize_does_not_eat_long_number_substring():
    assert desensitize("订单 13812345678 到了吗") == "订单 [手机号] 到了吗"

def test_dedupe_keeps_first_and_strips():
    out = dedupe([{"text": " a "}, {"text": "a"}, {"text": "b"}, {"text": ""}])
    assert [s["text"] for s in out] == ["a", "b"]

def _samples(n_per_class: int = 20) -> list[dict]:
    out = []
    for name in TOPIC_NAMES:
        for i in range(n_per_class):
            out.append({"text": f"{name}-{i}", "labels": [name]})
    return out

def test_split_ratio_and_no_leak():
    train, val, test = split_dataset(_samples())
    total = len(train) + len(val) + len(test)
    assert total == 17 * 20
    assert abs(len(test) / total - 0.1) < 0.02
    assert abs(len(val) / total - 0.1) < 0.02
    assert_no_leak(train, val, test)

def test_every_class_appears_in_each_split():
    train, val, test = split_dataset(_samples())
    for split in (train, val, test):
        seen = {lb for s in split for lb in s["labels"]}
        assert seen == set(TOPIC_NAMES)

def test_tiny_combo_goes_to_train_only():
    small = [{"text": f"tiny-{i}", "labels": ["账号", "评价"]} for i in range(2)]
    train, val, test = split_dataset(small)
    assert len(train) == 2 and val == [] and test == []

def test_assert_no_leak_raises_on_overlap():
    import pytest
    with pytest.raises(ValueError):
        assert_no_leak([{"text": "x"}], [{"text": "x"}], [])
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_ch10_corpus_lib.py -q`
Expected: FAIL(`ModuleNotFoundError: scripts.ch10.corpus_lib`)

- [ ] **Step 3: 实现 `scripts/ch10/corpus_lib.py`**

正则:手机号 `(?<!\d)1[3-9]\d{9}(?!\d)`;**长数字串 `\d{10,}` 先跑**(手机号是 11 位,会被单号规则一并覆盖,统一落 `[单号]` 也可——测试已按此约定);微信/QQ `(微信|weixin|wx|QQ|qq)[号:: ]*[A-Za-z0-9_-]{5,}` → 保留前缀 + `[账号]`。划分按 spec D6。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_ch10_corpus_lib.py -q`
Expected: PASS(7 passed)

- [ ] **Step 5: 提交**

```bash
git add scripts/__init__.py scripts/ch10/__init__.py scripts/ch10/corpus_lib.py tests/test_ch10_corpus_lib.py dev-notes/ch10.md
git commit -m "feat(ch10): 语料纯函数(脱敏/去重/分层划分/泄漏硬闸)"
```

---

### Task 4: ML 依赖组与产物忽略规则

**Files:**
- Modify: `pyproject.toml`
- Modify: `.gitignore`

**Interfaces:**
- Produces: `uv run --group ml python -c "import torch, transformers, sklearn, onnxruntime"` 可用;`torch==2.9.1+cu126`。

- [ ] **Step 1: 改 `pyproject.toml`**

追加(不改 `[project] dependencies`):

```toml
[dependency-groups]
ml = ["torch>=2.9,<2.10", "transformers>=5.22", "accelerate>=1.15",
      "scikit-learn>=1.9", "onnx>=1.23", "onnxruntime>=1.31",
      "tokenizers>=0.23", "numpy>=2.4"]  # (2.5 需 Python≥3.12,项目承诺 ≥3.11)

[tool.uv.sources]
torch = [{ index = "pytorch-cu126", group = "ml" }]

[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true
```

`.gitignore` 追加:

```
/data/ch10/model/
/data/ch10/onnx/
/data/ch10/checkpoints/
/data/ch10/corpus_*.jsonl
/data/ch10/dataset/
```

- [ ] **Step 2: 锁定并安装**

```bash
uv lock
uv sync --group ml
```

Expected:`uv lock` 成功;`uv sync --group ml` 装完 torch(约 2.5GB,首次 5–15 分钟)。

- [ ] **Step 3: 验证组与 CUDA**

```bash
uv run --group ml python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
grep -n "torch" pyproject.toml
```

Expected:第一行 `2.9.1+cu126 True`;`torch` 只出现在 `[dependency-groups] ml` 与 `[tool.uv.sources]`,不出现在 `[project] dependencies`(「主依赖零污染」的判据是**声明面**,不是安装面——`uv sync --group ml` 装进同一个 `.venv` 后,plain `uv run` 也能 import,uv 不会因未请求该组而卸载;这正是期望行为,不额外验证)。

- [ ] **Step 4: 全量回归**

Run: `uv run pytest -q`
Expected: 全绿(依赖组不影响默认环境)

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add pyproject.toml uv.lock .gitignore dev-notes/ch10.md
git commit -m "build(ch10): ML 依赖组(cu126)与数据产物忽略规则"
```

---

### Task 5: 灌池脚本(真实链路)

**Files:**
- Create: `scripts/ch10/seed_pool.py`
- Produces: `data/ch10/seed_pool_report.json`

**Interfaces:**
- Consumes: `POST /api/chat`(服务已在 8000 运行)、`LowConfidenceRepo`
- Produces:
  - `SEED_QUESTIONS: list[dict]` —— `[{"text": str, "class": str}]`,17 类每类 ≥3 条(共 ≥51 条),以政策/商品/售后政策口径提问,含方言、错别字、多诉求句
  - CLI:`uv run python scripts/ch10/seed_pool.py --base-url http://127.0.0.1:8000 --target 40`

**验证方式(替代 TDD,数据类)**:真跑脚本,池内新增 ≥40 条,报告落盘。

- [ ] **Step 1: 写脚本**

要点:
1. 每条问题新建会话(`conversation_id` 缺省、`user_id="ch10-seed"`);
2. `httpx.AsyncClient(timeout=180)` 流式 `POST /api/chat`,逐行解析 `data: {...}`;记录 `low_conf` 帧与 `error` 帧;
3. 发完按会话 id 查 `low_confidence_questions`(`conversation_id = int(cid)`),判定落池与否;
4. 每类至少 3 条;问题写成「政策/商品知识」口气,避免纯业务/物流单号类问法(会走业务路不落池):例如「买大了想退」「猫窝的尺寸怎么选」「发票抬头开错了能重开吗」「猫砂盆电机坏了保修多久」「会员积分能抵钱吗」「价保怎么申请」「优惠券能和满减一起用吗」;
5. 方言/错别字/多诉求各占约 10–15%:如「俺买的猫窝大了想退」「退活要自己付邮费吗」「催下快递,对了这个有色差还能换不」;
6. 停止条件:池内新增(按 `user_id='ch10-seed'` 的会话关联行计)达到 `--target`(默认 40)即停;未达标打印未落池问题清单与原因,退出码 1;
7. 报告 `data/ch10/seed_pool_report.json`:`{ran_at, target, pooled, attempted, per_class, not_pooled:[{text, reason}]}`,原子写。

- [ ] **Step 2: 前置检查并真跑**

```bash
curl -sS http://127.0.0.1:8000/api/health
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python scripts/ch10/seed_pool.py --target 40
```

Expected:报告 `pooled >= 40`;若服务未起先 `uv run uvicorn app.main:app --port 8000`。

- [ ] **Step 3: 数据验证**

```bash
uv run python - <<'PY'
import asyncio, sys; sys.path.insert(0, '.')
from sqlalchemy import text
async def main():
    from app.core.config import get_settings
    from app.db.engine import create_db_engine
    e = create_db_engine(get_settings())
    async with e.connect() as c:
        print((await c.execute(text(
            "SELECT COUNT(*) FROM low_confidence_questions lc "
            "JOIN conversations c ON c.id = lc.conversation_id "
            "WHERE c.user_id = 'ch10-seed'"))).scalar())
    await e.dispose()
asyncio.run(main())
PY
```

Expected:≥ 40。

- [ ] **Step 4: 追记 dev-notes(含落池率与未落池原因)并提交**

```bash
git add scripts/ch10/seed_pool.py data/ch10/seed_pool_report.json dev-notes/ch10.md
git commit -m "feat(ch10): 灌池脚本(真实 /api/chat 链路,17 类覆盖)"
```

---

### Task 6: 预标 prompt 与黄金样例闸

**Files:**
- Create: `scripts/ch10/prelabel.py`
- Create: `scripts/ch10/validate_golden.py`
- Create: `data/ch10/golden_samples.jsonl`
- Produces: 终端通过率;退出码 0/1

**Interfaces:**
- Consumes: `app.core.taxonomy.terminology_table`、`app.core.llm.get_chat_model`
- Produces:
  - `PRELABEL_PROMPT: str`
  - `async def prelabel_one(llm, text: str) -> list[str]`
  - `async def prelabel_batch(llm, texts: list[str], concurrency: int = 4) -> list[list[str]]`
  - 黄金样例 30 条:`{"text": str, "labels": [...]}`

**验证方式(替代 TDD,Prompt 类)**:30 条黄金样例逐条判定,通过率 ≥ 80%(24/30)放行。

- [ ] **Step 1: 写 30 条黄金样例**

覆盖:多标签 8 条(如「买大了想退」→ 尺码+退换货)、方言 6 条、错别字 4 条、近邻 8 条(修/退、运费/物流、价保/优惠)、单标签 4 条。每条标签必须是 `TOPIC_NAMES` 子集且非空。文件 `data/ch10/golden_samples.jsonl`(一行一条,`ensure_ascii=False`)。

- [ ] **Step 2: 写 `prelabel.py`**

Prompt 必须写死:17 类术语表(`terminology_table()`);字面铁律(「买大了想退」→ 尺码+退换货;「这鞋买大了一码」→ 只标尺码);近邻边界三句;方言/错别字看穿规则;标签只能取术语表原文。`with_structured_output` 用 pydantic `_Labeled(labels: list[str])`;越界标签丢弃,空则 `["其他"]`;调用异常打印后兜底 `["其他"]`。

- [ ] **Step 3: 写 `validate_golden.py`**

逐条调 `prelabel_one`,判定「预测标签集合 == 标准集合」;打印每条失败(标准 vs 预测)与总通过率;退出码 0(≥80%)/ 1。

- [ ] **Step 4: 真跑(前置:本地模型网关在线)**

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python scripts/ch10/validate_golden.py
```

Expected:`30 条通过 ≥24,通过率 ≥80.0%,RESULT: PASS`,退出码 0。不达标改 prompt 重跑(最多 3 轮),仍不达标停下来问用户。

- [ ] **Step 5: 追记 dev-notes(通过率与失败样例)并提交**

```bash
git add scripts/ch10/prelabel.py scripts/ch10/validate_golden.py data/ch10/golden_samples.jsonl dev-notes/ch10.md
git commit -m "feat(ch10): 预标 prompt 与 30 条黄金样例闸"
```

---

### Task 7: 语料流水线(捞取 → 清洗 → 预标 → 模拟补足 → 抽审)

**Files:**
- Create: `scripts/ch10/build_corpus.py`
- Produces: `data/ch10/corpus_raw.jsonl`、`corpus_clean.jsonl`、`corpus_labeled.jsonl`、`sample_review.md`

**Interfaces:**
- Consumes: `TopicClassificationsRepo.list_unclassified`(取池文本)、`corpus_lib`、`prelabel`
- Produces:
  - `TARGET_PER_CLASS = 60`、`SIM_BATCH = 20`
  - `async def simulate(llm, name: str, need: int) -> list[dict]`
  - `async def clean_texts(llm, texts: list[str], concurrency: int = 4) -> list[str]`

**验证方式(替代 TDD,数据类)**:真跑,检查四份产物存在、各类计数 ≥60、抽审文件非空。

- [ ] **Step 1: 写脚本**

流程:
1. `list_unclassified(limit=1000)` 取真实问题文本 → `corpus_raw.jsonl`(`origin="pool"`);
2. 清洗:脱敏 → 去重 → LLM 修错别字/乱格式(不改语义、不改口语风格;失败保留原文)→ 再去重 → `corpus_clean.jsonl`;
3. 预标:`prelabel_batch` → `corpus_labeled.jsonl`;
4. 模拟补足:按标签计数,每类补到 `TARGET_PER_CLASS`;prompt 仿 Task 6 术语表,要求方言 ~15%、错别字 ~10%、多诉求 ~15%,自带标签;缺主标签补上、越界丢弃;小批多次(`SIM_BATCH=20`),单批失败重试 ≤5 次;
5. 抽审:`sample_review.md` = 真实池全量 + 每类模拟抽 5 条(seed=42),格式「问题 → 标签」;
6. 人工修正入口:若 `data/ch10/label_overrides.jsonl` 存在,按 `text` 覆盖标签后再落 `corpus_labeled.jsonl`。

- [ ] **Step 2: 真跑**

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python scripts/ch10/build_corpus.py
```

Expected:四份产物落盘;各类计数 ≥60;终端打印「语料总量 N」。

- [ ] **Step 3: 数据验证**

```bash
uv run python - <<'PY'
import json
from collections import Counter
from pathlib import Path
rows = [json.loads(l) for l in Path('data/ch10/corpus_labeled.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
c = Counter(lb for r in rows for lb in r['labels'])
print('total', len(rows)); print(dict(sorted(c.items(), key=lambda x: -x[1])))
assert min(c.values()) >= 60, c
print('pool samples', sum(1 for r in rows if r.get('origin') == 'pool'))
PY
```

Expected:`min(c.values()) >= 60`;pool 样本数 ≥40。

- [ ] **Step 4: 人工抽审停点**

把 `sample_review.md` 交用户审阅;用户指出错标后写进 `label_overrides.jsonl`(一行 `{"text": "...", "labels": [...]}`),重跑 Step 1 让覆盖生效。**此步必须等用户回复后才能进入 Task 8。**

- [ ] **Step 5: 追记 dev-notes(抽审结论)并提交**

```bash
git add scripts/ch10/build_corpus.py dev-notes/ch10.md
[ -f data/ch10/label_overrides.jsonl ] && git add data/ch10/label_overrides.jsonl
git commit -m "feat(ch10): 语料流水线(清洗/预标/模拟补足/抽审导出)"
```

(产物 jsonl 与 sample_review.md 被 gitignore 或不提交,只提交脚本、overrides 与 dev-notes。)

---

### Task 8: 数据集划分与训练集增强

**Files:**
- Create: `scripts/ch10/build_dataset.py`
- Produces: `data/ch10/dataset/{train,val,test}.jsonl`

**Interfaces:**
- Consumes: `corpus_lib.split_dataset`、`corpus_lib.assert_no_leak`、`corpus_labeled.jsonl`、可选 `label_overrides.jsonl`
- Produces: 三份 jsonl(`{"text","labels"}`)+ 终端各类分布

**验证方式(替代 TDD,数据类)**:真跑 + 泄漏自检通过。

- [ ] **Step 1: 写脚本**

1. 读 `corpus_labeled.jsonl`,按 `label_overrides.jsonl` 覆盖;
2. `split_dataset` 切三份;
3. 增强只扩训练集:每条训练样本 LLM 改写 1 个变体(同义词替换 / 句式微调),失败丢弃;变体撞任何原句(含验证/测试)即丢;
4. `assert_no_leak` 硬闸;打印三份条数与每类计数;
5. 原子写三份 jsonl。

- [ ] **Step 2: 真跑 + 验证**

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python scripts/ch10/build_dataset.py
uv run python -c "import json,pathlib; d=pathlib.Path('data/ch10/dataset'); print({p.stem: sum(1 for l in p.read_text(encoding='utf-8').splitlines() if l.strip()) for p in d.glob('*.jsonl')})"
```

Expected:train 明显多于 val/test;val/test 各约总量 10%;无泄漏异常。

- [ ] **Step 2b: 泄漏复核**

```bash
uv run python - <<'PY'
import json
from pathlib import Path
def load(n): return [json.loads(l)['text'] for l in Path(f'data/ch10/dataset/{n}.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
tr, va, te = load('train'), load('val'), load('test')
assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
print('leak check ok', len(tr), len(va), len(te))
PY
```

- [ ] **Step 3: 提交**

```bash
git add scripts/ch10/build_dataset.py dev-notes/ch10.md
git commit -m "feat(ch10): 80/10/10 分层划分与仅训练集增强"
```

---

### Task 9: 全参微调

**Files:**
- Create: `scripts/ch10/train.py`
- Produces: `data/ch10/model/{config.json,model.safetensors,tokenizer*,threshold.json}`、`data/ch10/reports/train_log.json`

**Interfaces:**
- Consumes: `TOPIC_NAMES / LABEL2ID / NUM_CLASSES`、`dataset/{train,val}.jsonl`
- Produces: 模型目录 + 阈值文件 `{"threshold": float, "val_micro_f1": float}`

**验证方式(替代 TDD,训练类)**:真训,验证集分数曲线落盘、早停可触发、阈值文件存在。

- [ ] **Step 1: 写脚本**

要点:
1. 首行 `os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")`;
2. `AutoTokenizer.from_pretrained("hfl/chinese-roberta-wwm-ext")`;`AutoModelForSequenceClassification.from_pretrained(..., num_labels=17, problem_type="multi_label_classification", id2label=ID2LABEL, label2id=LABEL2ID)`;
3. 编码成 float 标签向量(BCE 要求 float),`max_length=128`;
4. `TrainingArguments`:输出 `data/ch10/checkpoints`,`eval_strategy="epoch"`,`save_strategy="epoch"`,`save_total_limit=2`,`load_best_model_at_end=True`,`metric_for_best_model="micro_f1"`,`greater_is_better=True`,`learning_rate=2e-5`,`per_device_train_batch_size=16`,`per_device_eval_batch_size=64`,`num_train_epochs=8`,`weight_decay=0.01`,`logging_steps=20`,`report_to="none"`,`seed=42`;
5. `compute_metrics` 用 sigmoid ≥ 0.5 算 micro/macro-F1;
6. `EarlyStoppingCallback(early_stopping_patience=2)`;
7. 训完在验证集上扫 0.30–0.70 步进 0.05:按原始 `probs >= t` 算 micro-F1(**不套空标签兜底**),严格更高才换,平手取更小阈值;
8. `save_model` + `save_pretrained` + 写 `threshold.json`;训练历史逐 epoch 落 `reports/train_log.json`(loss、val micro/macro-F1、最终早停轮次、最优阈值)。

- [ ] **Step 2: 真跑**

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run --group ml python scripts/ch10/train.py
```

Expected:训练完成(8GB 显存、batch 16 约 10–30 分钟);`eval_micro_f1` 逐 epoch 上升或早停;`threshold.json` 落盘。

- [ ] **Step 3: 验证产物**

```bash
ls data/ch10/model data/ch10/reports
uv run python -c "import json; d=json.load(open('data/ch10/model/threshold.json')); print(d); assert 0.3 <= d['threshold'] <= 0.7"
uv run python -c "import json; h=json.load(open('data/ch10/reports/train_log.json')); print(len(h['epochs']), h['best_val_micro_f1']); assert len(h['epochs']) >= 1"
```

- [ ] **Step 4: 阈值扫描复核(与训练同源)**

`train.py` 已把九个候选线的 `{threshold, micro_f1}` 列表写进 `train_log.json` 的 `threshold_scan`;验证 `best_threshold == threshold.json["threshold"]`。

- [ ] **Step 5: 追记 dev-notes(验证集曲线、早停轮次、阈值)并提交**

```bash
git add scripts/ch10/train.py data/ch10/reports/train_log.json dev-notes/ch10.md
git commit -m "feat(ch10): RoBERTa-wwm-ext 全参微调与阈值扫描"
```

---

### Task 10: 推理纯函数(阈值与空标签兜底)

**Files:**
- Create: `scripts/ch10/inference_lib.py`
- Test: `tests/test_ch10_inference_lib.py`

**Interfaces:**
- Produces: `apply_threshold(probs, threshold) -> np.ndarray` —— `probs` 形状 `(n, 17)`;过线置 1;某行全 0 取 argmax 兜底置 1

- [ ] **Step 1: 写失败测试**

```python
import numpy as np
from scripts.ch10.inference_lib import apply_threshold

def test_threshold_marks_all_above():
    probs = np.array([[0.9, 0.2, 0.8], [0.1, 0.1, 0.1]])
    out = apply_threshold(probs, 0.5)
    assert out[0].tolist() == [1, 0, 1]

def test_empty_row_falls_back_to_argmax():
    probs = np.array([[0.1, 0.4, 0.3]])
    assert apply_threshold(probs, 0.5).tolist() == [[0, 1, 0]]

def test_empty_input():
    assert apply_threshold(np.zeros((0, 3)), 0.5).shape == (0, 3)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run --group ml pytest tests/test_ch10_inference_lib.py -q`
Expected: FAIL(`ModuleNotFoundError`)

- [ ] **Step 3: 实现**

模块只依赖 numpy(serve 的轻运行时也能 import)。实现逐行判定,全 0 行 `probs[r].argmax()`。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run --group ml pytest tests/test_ch10_inference_lib.py -q`
Expected: PASS(3 passed)

- [ ] **Step 5: 提交**

```bash
git add scripts/ch10/inference_lib.py tests/test_ch10_inference_lib.py dev-notes/ch10.md
git commit -m "feat(ch10): 阈值应用与空标签兜底纯函数"
```

---

### Task 11: 测试集评测

**Files:**
- Create: `scripts/ch10/evaluate.py`
- Produces: `data/ch10/reports/eval_report.{md,json}`、`data/ch10/reports/error_samples.md`

**Interfaces:**
- Consumes: `data/ch10/model/`、`dataset/test.jsonl`、`inference_lib.apply_threshold`
- Produces: 每类 P/R/F1/support/tn/fp/fn/tp、micro/macro、错例清单

**验证方式(替代 TDD,评估类)**:真跑,报告两份落盘且数字一致。

- [ ] **Step 1: 写脚本**

1. 加载模型与 tokenizer(CUDA 可用则 cuda,否则 cpu),`max_length=128`,batch 32;
2. `apply_threshold` 出预测;`precision_recall_fscore_support` 每类 + micro/macro;`multilabel_confusion_matrix` 出每类 TN/FP/FN/TP;
3. `eval_report.md`:汇总行 + 每类表 + 混淆矩阵段;`eval_report.json`:同数据的结构化版(含 `ran_at`、`test_size`、`threshold`);
4. 判错样本 `error_samples.md`:预测集合 != 标准集合的句子,标「漏打 / 多打 / 错位」与具体标签;
5. 原子写三份文件。

- [ ] **Step 2: 真跑**

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run --group ml python scripts/ch10/evaluate.py
```

- [ ] **Step 3: 验证**

```bash
ls data/ch10/reports/eval_report.md data/ch10/reports/eval_report.json data/ch10/reports/error_samples.md
uv run python -c "import json; d=json.load(open('data/ch10/reports/eval_report.json')); print(d['test_size'], d['micro'], len(d['classes'])); assert len(d['classes'])==17"
```

- [ ] **Step 4: 人工复核错例**

把 `error_samples.md` 交用户抽看;结论(错在哪一类/是否标注本身有毛病)写进 `dev-notes/ch10.md` 与 `eval_report.md` 的「复核结论」段。

- [ ] **Step 5: 提交**

```bash
git add scripts/ch10/evaluate.py data/ch10/reports/eval_report.md data/ch10/reports/eval_report.json data/ch10/reports/error_samples.md dev-notes/ch10.md
git commit -m "feat(ch10): 留出测试集评测(每类 P/R/F1 + 混淆矩阵 + 错例)"
```

---

### Task 12: ONNX 导出与一致性校验

**Files:**
- Create: `scripts/ch10/export_onnx.py`
- Produces: `data/ch10/onnx/{model.onnx,tokenizer.json,threshold.json}`、`data/ch10/reports/export_report.json`

**Interfaces:**
- Consumes: `data/ch10/model/`、`dataset/test.jsonl`
- Produces: 一致性报告 `{ran_at, checked, mismatch, passed, onnx_bytes, opset}`

**验证方式(替代 TDD,训练/导出一致性)**:真跑,测试集全量预测一致。

- [ ] **Step 1: 写脚本**

要点:包一层 `LogitsWrapper` 只回 logits;`torch.onnx.export(..., dynamo=False, opset_version=17, input_names=["input_ids","attention_mask","token_type_ids"], output_names=["logits"], dynamic_axes=批次/序列两轴)`;`tokenizer.save_pretrained(onnx_dir)` 带出 `tokenizer.json`;复制 `threshold.json`;校验时**重新加载** torch 参照模型,与 onnxruntime 在测试集逐批比对 logits(`atol=1e-3`)与过线标签;不一致条数 >0 则写报告后 `SystemExit`。

- [ ] **Step 2: 真跑**

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run --group ml python scripts/ch10/export_onnx.py
```

Expected:`ONNX 导出并校验通过(… 条预测完全一致)`。

- [ ] **Step 3: 验证报告**

```bash
uv run python -c "import json; d=json.load(open('data/ch10/reports/export_report.json')); print(d); assert d['passed'] and d['mismatch']==0"
```

- [ ] **Step 4: 提交**

```bash
git add scripts/ch10/export_onnx.py data/ch10/reports/export_report.json dev-notes/ch10.md
git commit -m "feat(ch10): ONNX 导出与 torch 预测一致性校验"
```

---

### Task 13: 推理服务(:8110)

**Files:**
- Create: `scripts/ch10/serve.py`

**Interfaces:**
- Consumes: `data/ch10/onnx/*`、`inference_lib.apply_threshold`、`TOPIC_NAMES`
- Produces:
  - `GET /healthz` → `{"ok": true}`
  - `POST /classify` → `{"results": [{"labels": [...], "scores": {类目: 0.0}}]}`
  - 启动:`uv run --group ml python scripts/ch10/serve.py`

**验证方式(替代 TDD,服务类)**:真起服务,healthz 与 classify 实测。

- [ ] **Step 1: 写服务**

只 import `onnxruntime` / `tokenizers` / `fastapi` / `numpy` / `uvicorn` / `app.core.taxonomy` / `inference_lib`,**不 import torch / transformers**。module 级加载 ONNX 与 `tokenizer.json`;tokenizer `enable_truncation(max_length=128)`、`enable_padding(pad_id=0, pad_token="[PAD]")`;构造 `input_ids / attention_mask / token_type_ids` 三个 int64 数组;`sigmoid` 后 `apply_threshold`;空输入回 `{"results": []}`;模型文件缺失时启动报清晰错误。

- [ ] **Step 2: 起服务并实测**

```bash
uv run --group ml python scripts/ch10/serve.py   # 终端 1
curl -sS http://127.0.0.1:8110/healthz           # 终端 2
curl -sS -X POST http://127.0.0.1:8110/classify -H "Content-Type: application/json" \
  --data-binary '{"texts":["买大了想退","快递到哪了"]}'
```

Expected:healthz `{"ok":true}`;classify 第一条 labels 同时含「尺码」「退换货」(验收 3),第二条含「物流」。

- [ ] **Step 3: 提交**

```bash
git add scripts/ch10/serve.py dev-notes/ch10.md
git commit -m "feat(ch10): ONNX 轻推理服务(/healthz + /classify)"
```

---

### Task 14: 旁路批量归类

**Files:**
- Create: `scripts/ch10/classify_pool.py`
- Test: `tests/test_ch10_classify_pool.py`

**Interfaces:**
- Consumes: `TopicClassificationsRepo.list_unclassified / insert_many`、`:8110/classify`
- Produces:
  - `async def classify_batch(client, service: str, texts: list[str]) -> list[dict]` —— 条数不等抛 `ValueError`
  - `async def run(session_factory, *, service="http://127.0.0.1:8110", min_batch=10, force=False, client=None, report_dir=Path("data/ch10/reports")) -> dict` —— 返回 `{status, pending, written, counts, skipped}`;`status ∈ {"empty","below_batch","done"}`

**验证方式**:纯函数 + 集成写库走 TDD;其调用外部服务的行为在 Task 17 验收真跑。

- [ ] **Step 1: 写失败测试**

```python
import pytest
from sqlalchemy import text

from app.repositories.low_confidence import LowConfidenceRepo
from app.repositories.topic_classifications import TopicClassificationsRepo
from scripts.ch10.classify_pool import classify_batch, run

class FakeClient:
    def __init__(self, results):
        self.results, self.calls = results, []
    async def post(self, url, json):
        self.calls.append(json)
        class R:
            def raise_for_status(self): pass
            def json(self_inner): return {"results": self.results}
        return R()

class DownClient:
    async def post(self, url, json):
        raise RuntimeError("connect refused")

async def test_classify_batch_rejects_count_mismatch():
    with pytest.raises(ValueError):
        await classify_batch(FakeClient([{"labels": ["物流"]}]), "http://x", ["a", "b"])

@pytest.mark.integration
async def test_run_below_batch_without_force(session_factory, tmp_path):
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.commit()
        await LowConfidenceRepo(s).insert(conversation_id=None, raw_question="有货吗",
                                          source="self_check", reason="x")
    out = await run(session_factory, min_batch=10, client=FakeClient([]),
                    report_dir=tmp_path)
    assert out["status"] == "below_batch" and out["written"] == 0

@pytest.mark.integration
async def test_run_writes_and_is_idempotent(session_factory, tmp_path):
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.commit()
        repo = LowConfidenceRepo(s)
        await repo.insert(conversation_id=None, raw_question="有货吗",
                          source="self_check", reason="x")
        await repo.insert(conversation_id=None, raw_question="买大了想退",
                          source="self_check", reason="x")
    client = FakeClient([{"labels": ["库存补货"]}, {"labels": ["尺码", "退换货"]}])
    out1 = await run(session_factory, min_batch=1, client=client, report_dir=tmp_path)
    out2 = await run(session_factory, min_batch=1, client=client, report_dir=tmp_path)
    assert out1["status"] == "done" and out1["written"] == 2
    assert out2["status"] == "empty" and out2["written"] == 0
    async with session_factory() as s:
        assert await TopicClassificationsRepo(s).count() == 2

@pytest.mark.integration
async def test_run_skips_blank_text_rows(session_factory, tmp_path):
    """三路文本全空的行不进批次、记 skipped,不把空串喂模型(Review Focus 5)。"""
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.commit()
        repo = LowConfidenceRepo(s)
        await repo.insert(conversation_id=None, raw_question="", source="self_check", reason="x")
        await repo.insert(conversation_id=None, raw_question="买大了想退",
                          source="self_check", reason="x")
    client = FakeClient([{"labels": ["尺码", "退换货"]}])
    out = await run(session_factory, min_batch=1, client=client, report_dir=tmp_path)
    assert out["skipped"] == 1 and out["written"] == 1
    assert client.calls == [{"texts": ["买大了想退"]}]

@pytest.mark.integration
async def test_run_propagates_service_error_and_writes_nothing(session_factory, tmp_path):
    """推理服务不在线:异常上抛、零写入、不留半批(Review Focus 1)。"""
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.commit()
        await LowConfidenceRepo(s).insert(conversation_id=None, raw_question="有货吗",
                                          source="self_check", reason="x")
    with pytest.raises(RuntimeError):
        await run(session_factory, min_batch=1, client=DownClient(), report_dir=tmp_path)
    async with session_factory() as s:
        assert await TopicClassificationsRepo(s).count() == 0
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_ch10_classify_pool.py -q`
Expected: FAIL(`ModuleNotFoundError`)

- [ ] **Step 3: 实现**

1. `list_unclassified(limit=1000)`,过滤空文本(记 skipped);
2. 空 → `status="empty"`;不足 `min_batch` 且非 `force` → `status="below_batch"`(不写报告外的东西);
3. 一次 POST;`zip(rows, results, strict=True)`;
4. `insert_many`;统计各类计数;
5. 写 `classify_run.json`(`ran_at/status/pending/written/counts/skipped`),原子写;
6. CLI `argparse`:`--min-batch 10`、`--force`、`--service`;异常退出码 1。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_ch10_classify_pool.py -q`
Expected: PASS(3 passed)

- [ ] **Step 5: 全量回归 + 恢复知识库**

```bash
uv run pytest -q
uv run python -m app.jobs.build_knowledge --rebuild
```

- [ ] **Step 6: 提交**

```bash
git add scripts/ch10/classify_pool.py tests/test_ch10_classify_pool.py dev-notes/ch10.md
git commit -m "feat(ch10): 旁路批量归类(凑批/条数校验/幂等写表)"
```

---

### Task 15: 主题分布 API

**Files:**
- Create: `app/api/routes_topics.py`
- Modify: `app/main.py`(生产分支挂路由 + `/topics` 页面路由)
- Test: `tests/test_ch10_topics_api.py`

**Interfaces:**
- Consumes: `TopicClassificationsRepo.list_all_with_text`、`TOPIC_NAMES`
- Produces:
  - `create_topics_router(session_factory) -> APIRouter`(prefix `/api/topics`)
  - `GET /api/topics/distribution` →
    `{"total": int, "latest_classified_at": str|null, "classes": [{"name","count","samples": [str, ...]}]}`(17 项按 `TOPIC_NAMES` 顺序;每类 samples ≤3 条、按文本去重)

- [ ] **Step 1: 写失败测试**

```python
import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text

from app.api.routes_topics import create_topics_router
from app.core.taxonomy import TOPIC_NAMES
from app.repositories.low_confidence import LowConfidenceRepo
from app.repositories.review_queue import ReviewQueueRepo
from app.repositories.topic_classifications import TopicClassificationsRepo

pytestmark = pytest.mark.integration

@pytest.fixture
async def clean(session_factory):
    async with session_factory() as s:
        await s.execute(text("DELETE FROM topic_classifications"))
        await s.execute(text("DELETE FROM low_confidence_questions"))
        await s.execute(text("DELETE FROM review_queue"))
        await s.commit()
    yield session_factory

def _client(factory):
    app = FastAPI(); app.include_router(create_topics_router(factory))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")

async def test_distribution_empty(clean):
    async with _client(clean) as c:
        d = (await c.get("/api/topics/distribution")).json()
    assert d["total"] == 0 and d["latest_classified_at"] is None
    assert [x["name"] for x in d["classes"]] == list(TOPIC_NAMES)
    assert all(x["count"] == 0 and x["samples"] == [] for x in d["classes"])

async def test_distribution_counts_and_dedupes_samples(clean):
    async with clean() as s:
        lc = LowConfidenceRepo(s); rq = ReviewQueueRepo(s); tc = TopicClassificationsRepo(s)
        rid = await rq.create(normalized_question="买大了想退", ai_suggested_answer=None)
        q1 = await lc.insert(conversation_id=None, raw_question="x", source="self_check", reason="x")
        q2 = await lc.insert(conversation_id=None, raw_question="y", source="self_check", reason="x")
        q3 = await lc.insert(conversation_id=None, raw_question="有货吗", source="self_check", reason="x")
        await lc.set_matched(q1, rid); await lc.set_matched(q2, rid)
        await tc.insert_many([{"question_id": q1, "labels": ["尺码", "退换货"]},
                              {"question_id": q2, "labels": ["尺码"]},
                              {"question_id": q3, "labels": ["库存补货"]}])
    async with _client(clean) as c:
        d = (await c.get("/api/topics/distribution")).json()
    by = {x["name"]: x for x in d["classes"]}
    assert d["total"] == 3
    assert by["尺码"]["count"] == 2 and by["尺码"]["samples"] == ["买大了想退"]  # 同文本去重
    assert by["退换货"]["count"] == 1
    assert by["库存补货"]["samples"] == ["有货吗"]
    assert d["latest_classified_at"] is not None
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_ch10_topics_api.py -q`
Expected: FAIL(`ImportError`)

- [ ] **Step 3: 实现路由与装配**

`routes_topics.py`:一次 `list_all_with_text()`,Python 侧按 `TOPIC_NAMES` 聚合;`samples` 按文本去重取前 3;`latest_classified_at` 取 `max(classified_at)` 的 `isoformat(timespec="seconds")`;空表返回 17 个零项。

`app/main.py`:生产分支(`engine is not None`)`app.include_router(create_topics_router(session_factory))`;页面路由:

```python
@app.get("/topics", include_in_schema=False)
async def topics() -> FileResponse:
    """主题分布页(ch10:17 类问题量,数据走 /api/topics/distribution)。"""
    return FileResponse(Path(__file__).parent / "static" / "topics.html")
```

- [ ] **Step 4: 跑测试确认通过 + 全量回归**

```bash
uv run pytest tests/test_ch10_topics_api.py -q
uv run pytest -q
uv run python -m app.jobs.build_knowledge --rebuild
```

- [ ] **Step 5: 提交**

```bash
git add app/api/routes_topics.py app/main.py tests/test_ch10_topics_api.py dev-notes/ch10.md
git commit -m "feat(ch10): 主题分布只读 API 与页面路由"
```

---

### Task 16: 主题分布页(Vibe Coding,主会话执行,不派子代理)

**Files:**
- Create: `app/static/topics.html`
- Modify: `app/static/index.html`、`kb.html`、`rag_eval.html`、`review.html`(导航加「主题」)

**Interfaces:**
- Consumes: `GET /api/topics/distribution`
- 不做 TDD / code review;用户描述效果,直接改。

- [ ] **Step 1: 写初版页面**

沿用既有像素风令牌(奶油纸底 + 墨线硬阴影 + 等宽字),纯 HTML/CSS:
- 顶部标题「主题分布」+ 统计卡(归类总量 / 最近归类时间);
- 17 类横向条形图,按 count 降序,条宽按最大值归一;第一名高亮;每类右侧 count;
- 每类下方 3 条样例问题(灰色小字);
- 空态:显示「还没有归类结果,先跑一批 classify_pool」;
- 拉取失败:顶部红色提示,不白屏。

- [ ] **Step 2: 四个既有页面加导航**

在各自 `<nav class="nav">` 中加:

```html
<a class="back" href="/topics">主题</a>
```

`/topics` 页自身为 `<a class="back active" href="/topics" aria-current="page">主题</a>`。

- [ ] **Step 3: 真浏览器核对**

起服务后打开 `http://localhost:8000/topics`,核对:17 行都在、排序正确、空态/有数据态都正常、导航五页互跳且当前页高亮。用户看过并指出要改的地方后,直接改到满意。

- [ ] **Step 4: 提交**

```bash
git add app/static/topics.html app/static/index.html app/static/kb.html app/static/rag_eval.html app/static/review.html dev-notes/ch10.md
git commit -m "feat(ch10): 主题分布页与五页导航"
```

---

### Task 17: README、三条验收与 finish

**Files:**
- Modify: `README.md`
- Modify: `dev-notes/ch10.md`

- [ ] **Step 1: README 补 ch10 段**

在页面表加 `/topics`;新增「主题分类器」小节:依赖组安装、灌池、流水线命令、训练/评测/导出/服务/批处理命令、产物路径、HF 镜像说明;在「注意事项」补 CUDA 版本与显存要求。

- [ ] **Step 2: 三条验收逐条真跑**

1. 评测报告:`uv run --group ml python scripts/ch10/evaluate.py` → `eval_report.md` 有 17 类 P/R/F1 与混淆矩阵;
2. 归类 + 页面:起 :8110 与 :8000,`uv run python scripts/ch10/classify_pool.py --force` → `classify_run.json` `status=done`;`curl /api/topics/distribution` 17 类计数非全零;浏览器 `/topics` 显示条形图;
3. 多诉求句:`curl -X POST :8110/classify` 传「买大了想退」→ labels 含「尺码」「退换货」。

- [ ] **Step 3: 整理测试结果与交付清单**

把全量 pytest 数字、黄金样例通过率、eval_report 摘要、ONNX 一致性条数、classify_run 统计写进 `dev-notes/ch10.md` 的 finish 段。

- [ ] **Step 4: 全量回归 + 恢复知识库**

```bash
uv run pytest -q
uv run python -m app.jobs.build_knowledge --rebuild
```

- [ ] **Step 5: 提交并收尾**

```bash
git add README.md dev-notes/ch10.md
git commit -m "docs(ch10): README 使用说明与验收结论"
```

然后按 `superpowers:finishing-a-development-branch` 处理分支合并。
