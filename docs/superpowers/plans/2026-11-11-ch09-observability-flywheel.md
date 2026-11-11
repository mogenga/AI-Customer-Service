# ch09 可观测性与数据飞轮 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 给客服系统接 Langfuse 全链路观测 + 按意图 token 账,并建成「低置信度问题池三入口 → 标准化查重待审队列 → 人工审核写回知识库」的数据飞轮,配自动化评估趋势流水线。

**Architecture:** 观测走 `compile().with_config({"callbacks": [handler]})` 编译时挂一次;意图标签用 `run_inline=True` 回调 + `propagate_attributes` 下的零成本 event 观测;飞轮由落池回调后台触发、作业兜底;评估趋势复用 ch04 指标写 `eval_runs`;审核后台 = 静态单页 + REST。

**Tech Stack:** Langfuse 自部署(独立 compose)、`langfuse>=5.2,<6` Python SDK、LangGraph 1.2、SQLAlchemy 2.0 async、FastAPI、复用 ch03 落库/向量化与 ch04 评估集。

**Spec:** `docs/superpowers/specs/2026-11-11-ch09-observability-flywheel-design.md`

## Global Constraints

- 技术选型定死:Langfuse 自部署;实现中发现走不通,停下来问用户,不许自行换方案。
- Langfuse 三配置(public_key/secret_key/base_url)不齐时一律不初始化 client、不挂回调、不 import langfuse;所有 langfuse 调用点必须 guard —— 观测是旁路,不许成为启动/请求硬依赖。
- DDL 已定稿:`sql/ch09.sql` 原样执行,不改表结构;ORM 的 ENUM 值与 DDL 中文值逐字一致。
- 面向人看的 JSON 一律 `ensure_ascii=False`。
- 测试命令:`uv run pytest -v`(全量);单文件 `uv run pytest tests/xxx.py -v`。每任务结束全量零回归再 commit。
- 过程留痕:每任务完成即在 `dev-notes/ch09.md` 追记四样(用户原话 / 关键产出 / 纠偏 / 翻车),不许收尾补记。
- 前端(Task 15)走 Vibe Coding,不套 TDD;其余任务全部 TDD。
- 纯 Prompt/数据类验证(标准化、查重、校准)用标注样例或评估集跑一遍替代单测。
- 所有 commit 消息结尾附 `Co-Authored-By: Claude Code <noreply@anthropic.com>`。
- 全章新增/修改测试文件统一打 `@pytest.mark.integration` 的只有真库用例;纯函数与 fake 用例不进 integration 标记。

## Review Focus

1. **Langfuse 未配置或进程内连不上时**:聊天、检索、飞轮、审核页必须完全照常(与无 Langfuse 版本行为一致),不能启动失败或请求 500。
2. **向量化上游(Milvus/embed)挂掉时点「通过」**:队列行必须仍为「待审」、本次插入的 pending chunk 必须被删除,重复点通过不能留下重复知识条目。
3. **库里有旧数据**:ch09 迁移前已存在的 `low_confidence_questions` 行 `retrieved_chunks` 为 NULL,详情页与 👎 回捞都必须正常渲染「无快照」,不能 500。
4. **同一会话并发落池**:两条问题同时触发飞轮,不能交错写出计数错乱或缺字段的队列行(单飞锁 + 单事务)。
5. **驳回过的缺口再次被问到**:查重必须命中该行并只累加 `occurrence_count`,不得复活成「待审」、不得新建重复行。

---

### Task 1: ORM 与仓储地基

**Files:**
- Modify: `app/db/models.py`(追加两个 ORM;`LowConfidenceQuestionORM` 加两列)
- Modify: `app/repositories/low_confidence.py`(insert 扩参 + 四个读方法)
- Create: `app/repositories/review_queue.py`(`ReviewQueueRepo` + `EvalRunRepo`)
- Test: `tests/test_ch09_repos.py`

**Interfaces:**
- Consumes: `app.db.models.Base`、`app.repositories.low_confidence.LowConfidenceRepo`(既有)。
- Produces:
  - `ReviewQueueORM.__tablename__ == "review_queue"`;字段 `id, normalized_question:str, ai_suggested_answer:str|None, occurrence_count:int, review_status:str, approved_answer:str|None, created_at, updated_at`
  - `EvalRunORM.__tablename__ == "eval_runs"`;字段 `id, triggered_by:str('定时'|'手动'), dataset_size:int, metrics:dict, created_at`
  - `LowConfidenceQuestionORM.retrieved_chunks: list|None`、`.matched_review_id: int|None`
  - `LowConfidenceRepo.insert(*, conversation_id, raw_question, source, reason, original_question=None, retrieved_chunks=None) -> int`
  - `LowConfidenceRepo.list_unmatched(limit: int = 50) -> list[LowConfidenceQuestionORM]`(matched_review_id IS NULL,id 升序)
  - `LowConfidenceRepo.set_matched(row_id: int, review_id: int) -> None`
  - `LowConfidenceRepo.get(row_id: int) -> LowConfidenceQuestionORM | None`
  - `LowConfidenceRepo.list_by_review(review_id: int) -> list[LowConfidenceQuestionORM]`(id 升序)
  - `ReviewQueueRepo(session)`:`list(status: str|None=None, page: int=1, page_size: int=20) -> tuple[list[ReviewQueueORM], int]`(occurrence_count 降序、id 降序;返回行与该过滤条件下总数)、`get(id) -> ReviewQueueORM|None`、`pending_candidates(limit: int = 50) -> list[ReviewQueueORM]`(**全部状态**,updated_at 降序)、`create(*, normalized_question, ai_suggested_answer) -> int`、`increment(review_id) -> None`、`approve(review_id, approved_answer) -> bool`(仅当前「待审」才更新)、`reject(review_id) -> bool`(仅「待审」)
  - `EvalRunRepo(session)`:`insert(*, triggered_by, dataset_size, metrics) -> int`、`list_recent(limit: int = 20) -> list[EvalRunORM]`(created_at/id 降序)

- [ ] **Step 1: 应用 DDL 并写失败测试**

```bash
docker exec -i cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service < sql/ch09.sql
```

`tests/test_ch09_repos.py`:fixture `clean_ch09_tables` 按 `low_confidence_questions → review_queue → eval_runs` 顺序 DELETE;用例名与断言:

```python
@pytest.mark.integration
async def test_insert_low_conf_with_snapshot(clean_ch09_tables): ...   # retrieved_chunks[0]["score"] == 0.91
@pytest.mark.integration
async def test_insert_low_conf_without_snapshot(clean_ch09_tables): ...  # retrieved_chunks is None
@pytest.mark.integration
async def test_review_create_increment_and_approve(clean_ch09_tables): ...  # count 3;approve → True;二次 approve → False
@pytest.mark.integration
async def test_pending_candidates_include_all_statuses(clean_ch09_tables): ...  # 驳回行也在候选里
@pytest.mark.integration
async def test_list_queue_orders_by_occurrence(clean_ch09_tables): ...  # 高计数在前,status 过滤生效
@pytest.mark.integration
async def test_set_matched_links_and_leaves_unmatched(clean_ch09_tables): ...  # 回写后不再出现在 list_unmatched
@pytest.mark.integration
async def test_eval_runs_roundtrip(clean_ch09_tables): ...  # 最新在前;metrics 原样读回
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_ch09_repos.py -v`
Expected: FAIL(`ImportError: ReviewQueueRepo` / `TypeError: insert() got an unexpected keyword argument 'retrieved_chunks'`)

- [ ] **Step 3: 实现 ORM 两表 + 两列,再实现仓储方法**

`app/db/models.py` 严格对齐 `sql/ch09.sql`;`retrieved_chunks` 用 `JSON(none_as_null=True)`(同 `FaithCaseORM.citations` 先例)。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_ch09_repos.py -v`
Expected: PASS

- [ ] **Step 5: 全量回归 + 冒烟无 Langfuse 形态**

Run: `uv run pytest -q`
Expected: 全绿(既有用例零回归)

- [ ] **Step 6: 追记 dev-notes 并提交**

```bash
git add app/db/models.py app/repositories/low_confidence.py app/repositories/review_queue.py tests/test_ch09_repos.py dev-notes/ch09.md
git commit -m "feat(ch09): 待审队列表与评估轮次表 ORM/仓储"
```

---

### Task 2: 置信度纯函数 + 快照构造

**Files:**
- Create: `app/services/evidence_confidence.py`
- Test: `tests/test_evidence_confidence.py`

**Interfaces:**
- Produces:
  - `VALID_SCORE_FLOOR = 0.3`、`VALID_COUNT_CAP = 3`、`GATE_WEIGHTS = (0.5, 0.25, 0.25)`
  - `compute_evidence_confidence(evidence: list[dict]) -> tuple[float, dict]`;dict 键固定为 `{"top1_score","valid_count","margin","top2_score"}`
  - `snapshot_evidence(items: list[dict], limit: int = 5) -> list[dict] | None`;每项保留 `{"n","chunk_id","section_path","question","answer","score"}`,**输入为空返回 None**

- [ ] **Step 1: 写失败测试**

```python
def test_empty_evidence_scores_zero(): ...            # (0.0, top1_score=0.0, valid_count=0)
def test_single_evidence_margin_equals_top1(): ...    # margin == top1
def test_equal_top1_top2_margin_zero(): ...           # margin 0.0
def test_valid_count_caps_at_three(): ...             # 5 条 0.9 → valid_count=5,分项 1.0
def test_score_is_weighted_sum_clipped(): ...         # 0.5*s1+0.25*min(n/3,1)+0.25*margin,≤1
def test_snapshot_caps_at_limit_and_orders_by_n(): ...  # 交错输入 → 按 n 取前 5
def test_snapshot_empty_returns_none(): ...
```

- [ ] **Step 2: 跑测试确认失败** — `uv run pytest tests/test_evidence_confidence.py -v` → FAIL(ModuleNotFoundError)

- [ ] **Step 3: 实现两个纯函数** — 按 spec §D10 公式;`clip01` 内部函数;非 dict 条目与非法 `score` 视为 0 分跳过。

- [ ] **Step 4: 跑测试确认通过** — PASS;再 `uv run pytest -q` 零回归。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/services/evidence_confidence.py tests/test_evidence_confidence.py dev-notes/ch09.md
git commit -m "feat(ch09): 证据置信度纯函数与落池快照构造"
```

---

### Task 3: 落池通道扩展(on_new 回调 + 快照参数)

**Files:**
- Modify: `app/services/low_confidence_sink.py`
- Modify: `app/graph/state.py`(`LowConfSink` Protocol)
- Test: `tests/test_low_confidence_repo.py`(追加用例)

**Interfaces:**
- Consumes: `LowConfidenceRepo.insert(..., retrieved_chunks=...)`(Task 1)
- Produces: `make_low_conf_sink(session_factory, *, on_new: Callable[[int], None] | None = None)`;
  sink 签名 `sink(raw_question, source, reason, conversation_id=None, *, original_question=None, retrieved_chunks=None) -> None`;
  `LowConfSink` Protocol 同步扩这两个 keyword-only 参数

- [ ] **Step 1: 写失败测试**

```python
async def test_sink_passes_snapshot_and_calls_on_new(monkeypatch): ...
# 假 insert 捕获 retrieved_chunks;on_new 收到 insert 返回的 id;insert 抛错 → on_new 不调用且 sink 不抛
async def test_sink_on_new_failure_does_not_propagate(monkeypatch): ...   # on_new 抛 RuntimeError → sink 正常返回
```

- [ ] **Step 2: 跑测试确认失败** — FAIL(`unexpected keyword argument 'on_new'`)

- [ ] **Step 3: 实现** — insert 成功后 `if on_new: on_new(rid)` 包在独立 try/except 里只 WARN。

- [ ] **Step 4: 跑测试确认通过** — PASS;全量零回归。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/services/low_confidence_sink.py app/graph/state.py tests/test_low_confidence_repo.py dev-notes/ch09.md
git commit -m "feat(ch09): 落池通道支持召回快照与入池回调"
```

---

### Task 4: 图级置信度闸升级

**Files:**
- Modify: `app/graph/nodes/retrieval.py`(`confidence_gate` 改签名)
- Modify: `app/graph/state.py`(`evidence_confidence` 键)
- Modify: `app/services/graph_service.py`(每轮 input 显式给该键)
- Modify: `app/core/config.py`(`evidence_confidence_threshold`)
- Test: `tests/test_graph_retrieval.py`(追加)

**Interfaces:**
- Consumes: `compute_evidence_confidence`、`snapshot_evidence`(Task 2);`Toolkit.low_conf_sink`(Task 3 签名)
- Produces: `async def confidence_gate(state: ChatGraphState, config: RunnableConfig) -> dict`;返回 `{"evidence_ok": bool, "evidence_pooled": bool | None, "evidence_confidence": float | None}`;
  `Settings.evidence_confidence_threshold: float = 0.5`(占位,Task 14 校准后回填并在注释写明来源)

- [ ] **Step 1: 写失败测试**

```python
async def test_gate_passes_when_confidence_above_threshold(): ...   # 0.9 分证据 → evidence_ok True
async def test_gate_blocks_and_pools_with_snapshot(): ...           # 低分证据 → sink 收到 retrieved_chunks 与 original_question;evidence_pooled True
async def test_gate_empty_evidence_does_not_repool(): ...           # evidence=[] 且 evidence_pooled=None → 不调 sink,evidence_ok False
async def test_gate_without_sink_still_blocks(): ...                # low_conf_sink None → 不抛,evidence_ok False
```

- [ ] **Step 2: 跑测试确认失败** — FAIL(`confidence_gate() takes 1 positional argument`)

- [ ] **Step 3: 实现** — 按 spec D10 三分支;落池 `reason=f"evidence_confidence={score:.3f} < {threshold}"` + 信号 JSON;`conversation_id` 取 `config["configurable"]["thread_id"]`。

- [ ] **Step 4: 跑测试确认通过** — PASS;全量零回归(注意 builder 里 `confidence_gate` 直接注册为节点,LangGraph 会按签名注入 config)。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/graph/nodes/retrieval.py app/graph/state.py app/services/graph_service.py app/core/config.py tests/test_graph_retrieval.py dev-notes/ch09.md
git commit -m "feat(ch09): 置信度闸升级为证据置信度判定"
```

---

### Task 5: 三个落池入口补召回快照

**Files:**
- Modify: `app/tools/knowledge.py`(闸落池带快照)
- Modify: `app/tools/after_sales.py`(同上)
- Modify: `app/graph/nodes/agent.py`(自检闸落池带快照)
- Test: `tests/test_tools_knowledge.py`、`tests/test_tools_after_sales.py`、`tests/test_graph_agent.py`(各追加)

**Interfaces:**
- Consumes: `snapshot_evidence`(Task 2);sink 的 `retrieved_chunks=`(Task 3)
- Produces: 落池调用统一形态 `sink(raw_question, source, reason, conversation_id, original_question=..., retrieved_chunks=snapshot_evidence(items))`

- [ ] **Step 1: 写失败测试**

```python
# test_tools_knowledge.py
async def test_gate_pool_includes_top5_snapshot(): ...        # 低分落池的 sink 收到 5 条以内、含 score/section_path
async def test_zero_recall_pools_with_empty_snapshot(): ...   # 零召回 → retrieved_chunks 为 None
# test_tools_after_sales.py
async def test_after_sales_gate_pool_includes_snapshot(): ...
# test_graph_agent.py
async def test_self_check_pools_with_state_evidence_snapshot(): ...  # 证据进背景块的那轮,自检拒答 → 快照 = state["evidence"] 前 5
```

- [ ] **Step 2: 跑测试确认失败** — FAIL(sink 未收到该参数)

- [ ] **Step 3: 实现** — `query_faq` 在 `_pool` 里接收 `ranked/rows` 构造快照;`after_sales_retrieve` 同款;agent 自检用 `snapshot_evidence(state.get("evidence") or [])`。

- [ ] **Step 4: 跑测试确认通过** — PASS;全量零回归。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/tools/knowledge.py app/tools/after_sales.py app/graph/nodes/agent.py tests/test_tools_knowledge.py tests/test_tools_after_sales.py tests/test_graph_agent.py dev-notes/ch09.md
git commit -m "feat(ch09): 检索闸与自检闸落池时保存召回快照"
```

---

### Task 6: 飞轮 Prompt 与标准化/查重处理器

> 纯 Prompt 部分用标注样例验证替代单测;处理器逻辑用 TDD。

**Files:**
- Create: `app/prompts/flywheel.py`(`NORMALIZE_SYSTEM_PROMPT`、`DEDUP_SYSTEM_PROMPT`)
- Create: `app/services/flywheel.py`
- Modify: `app/core/config.py`(`flywheel_model`)
- Test: `tests/test_flywheel.py`

**Interfaces:**
- Consumes: 仓储(Task 1);`parse_json_object`(`app.knowledge.query_rewrite`)
- Produces:
  - `normalize_question(llm, raw_question: str) -> tuple[str, str | None]`(标准问题、示例答案)
  - `dedup_question(llm, normalized_question: str, candidates: list[dict]) -> int | None`
  - `class FlywheelProcessor`: `__init__(session_factory, llm, settings)`、`on_new(row_id: int) -> None`、`async process_one(row_id: int) -> bool`、`async process_pending(limit: int = 20) -> dict`(返回 `{"processed","merged","created","skipped"}`)

- [ ] **Step 1: 写失败测试(处理器)**

```python
async def test_process_one_creates_new_queue_row(): ...        # matched_review_id 回写新行 id
async def test_process_one_merges_into_rejected_row(): ...     # 命中「驳回」行 → 计数+1、状态不变、不新建
async def test_hallucinated_duplicate_id_skips_and_leaves_null(): ...  # mid 不在候选 → False,matched 仍 NULL
async def test_normalize_fallback_on_bad_json(): ...           # 两次坏 JSON → 标准问题=原话截断,示例答案 None
async def test_candidates_empty_skips_dedup_call(): ...        # 候选空 → 不调 dedup_question
async def test_on_new_schedules_single_task(): ...             # on_new 后 await asyncio.sleep(0) 恰好处理一次
async def test_process_pending_counts_and_skips_repeated_failures(): ...  # 同一行连续失败 3 次后进入跳过名单
```

- [ ] **Step 2: 跑测试确认失败** — FAIL(ModuleNotFoundError)

- [ ] **Step 3: 实现 prompt 与处理器** — prompt 约束照 spec D13/D14;标准化用 `parse_json_object` + 一次重试 + 降级;查重输出 `{"duplicate_id","reason"}`,越界记 WARN 返回 False;`process_one` 的两步写在同一 session 一次提交。

- [ ] **Step 4: 跑测试确认通过** — PASS;全量零回归。

- [ ] **Step 5: 标注样例验证两个 prompt(非 TDD 口径)**

```bash
uv run python scripts/verify_flywheel_prompts.py
```

- 脚本本步创建:内置 8 条口语问题(含情绪、错别字、多意图)与 6 组查重样例(3 组同义、3 组不同),逐条真模型跑并打印判定;
- 标准化「保义、可检索、≤200 字」≥7/8 通过;查重 6/6 判对;
- 任一不达标 → 改 prompt 措辞重跑,最多两轮;仍不达标记录实际结果并停下问用户;
- 退出码:全达标 0,否则 1。

- [ ] **Step 6: 追记 dev-notes 并提交**

```bash
git add app/prompts/flywheel.py app/services/flywheel.py app/core/config.py tests/test_flywheel.py scripts/verify_flywheel_prompts.py dev-notes/ch09.md
git commit -m "feat(ch09): 飞轮标准化与查重处理器"
```

---

### Task 7: 飞轮作业与生产装配

**Files:**
- Modify: `app/core/jobs.py`(`build_default_registry` 增 `flywheel-process`)
- Modify: `app/main.py`(构造 `FlywheelProcessor`、绑定 sink `on_new`、挂 `app.state.flywheel`)
- Test: `tests/test_jobs_runner.py`(追加)

**Interfaces:**
- Consumes: `FlywheelProcessor`(Task 6);`make_low_conf_sink(..., on_new=...)`(Task 3)
- Produces: 作业名 `"flywheel-process"`,接受 `params={"limit": int}`;`app.state.flywheel: FlywheelProcessor | None`

- [ ] **Step 1: 写失败测试** — `test_registry_includes_flywheel_process`(默认注册表名字集合含 `flywheel-process`,用 fake session_factory/llm 调一次返回统计 dict)。

- [ ] **Step 2: 跑测试确认失败** — FAIL(KeyError)

- [ ] **Step 3: 实现** — 注册表闭包:构造 `FlywheelProcessor`,调 `process_pending(limit=int(params.get("limit", 20)))`;main 生产分支先建 processor 再建 sink(`on_new=processor.on_new`),InMemory 形态两者为 None。

- [ ] **Step 4: 跑测试确认通过** — PASS;全量零回归。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/core/jobs.py app/main.py tests/test_jobs_runner.py dev-notes/ch09.md
git commit -m "feat(ch09): 飞轮处理作业与生产装配接线"
```

---

### Task 8: 审核后台 API(队列/详情/通过/驳回)

**Files:**
- Create: `app/api/routes_review.py`
- Modify: `app/main.py`(仅生产形态挂载)
- Test: `tests/test_review_api.py`

**Interfaces:**
- Consumes: `ReviewQueueRepo`(Task 1)、`KnowledgeChunkRepo.insert_chunks`、`run_phase_b`、`VectorizeDeps`
- Produces: 工厂 `create_review_router(session_factory, settings, *, vectorize: Callable[[], Awaitable[int]] | None = None)`;
  路由前缀 `/api/review`;`vectorize` 注入点供测试,缺省构造生产 `run_phase_b`

- [ ] **Step 1: 写失败测试**

```python
async def test_queue_list_and_detail(): ...                    # 列表字段;详情含 raws 与 retrieved_chunks
async def test_approve_writes_chunk_and_flips_status(): ...    # 真库:knowledge_chunks 新行 + 状态「通过」
async def test_approve_vectorize_failure_rolls_back(): ...     # fake vectorize 抛错 → 502、状态待审、chunk 被删
async def test_approve_requires_pending_and_nonempty_answer(): ...  # 已通过 409;空答案 422;不存在 404
async def test_reject_only_from_pending(): ...                 # 驳回后 detail 可读,再驳回 409
```

- [ ] **Step 2: 跑测试确认失败** — FAIL(ModuleNotFoundError)

- [ ] **Step 3: 实现** — 按 spec D15;rollback 用新方法 `KnowledgeChunkRepo.delete_by_ids(ids)`(本步一并加,含单测)。

- [ ] **Step 4: 跑测试确认通过** — PASS;全量零回归。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/api/routes_review.py app/main.py app/repositories/knowledge_chunks.py tests/test_review_api.py dev-notes/ch09.md
git commit -m "feat(ch09): 审核后台接口与通过写回知识库"
```

---

### Task 9: 👎 反馈接口

**Files:**
- Create: `app/api/routes_feedback.py`
- Modify: `app/main.py`(生产形态挂载;传入 graph 取 checkpoint)
- Test: `tests/test_feedback_api.py`

**Interfaces:**
- Consumes: `GraphChatService.graph`(`aget_state`)、`LowConfidenceRepo.insert`、`snapshot_evidence`
- Produces: `create_feedback_router(session_factory, graph, *, on_new: Callable[[int], None] | None = None)`;
  `POST /api/feedback` body `{conversation_id: str, question: str}` → `{ok: True, pooled: bool}`;DB 不可用 → 503

- [ ] **Step 1: 写失败测试**

```python
async def test_down_feedback_pools_with_checkpoint_snapshot(): ...   # fake graph 快照 user_message 相同 → 带上 evidence 前 5
async def test_down_feedback_without_matching_turn_pools_without_snapshot(): ...
async def test_feedback_503_when_db_down(): ...                      # bomb session_factory
async def test_feedback_pool_triggers_flywheel_on_new(): ...         # 注入 on_new 被调用
```

- [ ] **Step 2: 跑测试确认失败** — FAIL(ModuleNotFoundError)

- [ ] **Step 3: 实现** — 去空白比较;`cid.isdecimal()` 才转 int;异常路径统一 503 文案。

- [ ] **Step 4: 跑测试确认通过** — PASS;全量零回归。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/api/routes_feedback.py app/main.py tests/test_feedback_api.py dev-notes/ch09.md
git commit -m "feat(ch09): 用户点踩落池接口与 checkpoint 快照回捞"
```

---

### Task 10: Langfuse 观测装配与意图标签

**Files:**
- Create: `app/core/observability.py`
- Modify: `app/graph/builder.py`(`callbacks` 参数)
- Modify: `app/services/graph_service.py`(`run_name` + `langfuse_session_id`)
- Modify: `app/graph/nodes/preprocess.py`(`classify_intent` 调 `tag_intent`)
- Modify: `app/core/config.py`(三个 langfuse 配置)
- Modify: `app/main.py`(生产构造 client/handler、lifespan 收尾)
- Modify: `pyproject.toml`(`langfuse>=5.2,<6`)
- Test: `tests/test_observability.py`、`tests/test_graph_builder.py`(追加)

**Interfaces:**
- Produces:
  - `langfuse_enabled(settings) -> bool`
  - `build_langfuse(settings) -> tuple[Langfuse | None, CallbackHandler | None]`(handler 为 `run_inline=True` 子类)
  - `tag_intent(intent: str, confidence: float) -> None`(未启用时 no-op;`propagate_attributes` + `create_event("intent-tagged")`)
  - `shutdown_langfuse(client) -> None`
  - `build_graph(..., callbacks: list | None = None)`;非 None 时 `compile(...).with_config({"callbacks": callbacks})`
  - `Settings.langfuse_public_key/secret_key/base_url`

- [ ] **Step 1: 写失败测试**

```python
async def test_build_graph_applies_callbacks_once_and_keeps_state(monkeypatch): ...
# fake handler 记录 on_chain_start;astream 一轮后至少被调用一次;aget_state 仍返回 StateSnapshot
async def test_graph_without_callbacks_unchanged(): ...          # callbacks=None → 不调 with_config(monkeypatch 计数)
async def test_tag_intent_noop_when_disabled(monkeypatch): ...   # 未配置 → 不 import 副作用、不抛
async def test_graph_service_config_carries_run_name_and_session(): ...  # _config() 键值
```

- [ ] **Step 2: 跑测试确认失败** — FAIL

- [ ] **Step 3: 实现** — 照 spec D3/D4/D6;`tag_intent` 整体 try/except 只 WARN;`create_event` 经 `get_client()`。

- [ ] **Step 4: 跑测试确认通过** — PASS;全量零回归(关键:单测无 key,观测分支不构造任何 client)。

- [ ] **Step 5: 真机冒烟(非单测)** — 起 `docker compose -f docker-compose.langfuse.yml up -d`(若尚未就绪,Task 13 前置),配好 `.env` 三键,问一句「退货政策是什么」,在 Langfuse UI 里确认 trace 出现且 `intent-tagged` 观测带 `intent:` 标签;失败则按 spec 风险节排查并记录。

- [ ] **Step 6: 追记 dev-notes 并提交**

```bash
git add app/core/observability.py app/graph/builder.py app/services/graph_service.py app/graph/nodes/preprocess.py app/core/config.py app/main.py pyproject.toml uv.lock tests/test_observability.py tests/test_graph_builder.py dev-notes/ch09.md
git commit -m "feat(ch09): Langfuse 观测装配与意图标签"
```

---

### Task 11: trace 数据面透传(工具/检索结果进 trace)

**Files:**
- Modify: `app/tools/registry.py`(`execute(..., trace_config=None)`)
- Modify: `app/graph/nodes/agent.py`(tools/ticket_confirm 传 config)
- Modify: `app/graph/nodes/retrieval.py`(query_faq 带 config)
- Modify: `app/graph/nodes/after_sales.py`(检索与取单带 config)
- Test: `tests/test_tool_registry.py`、`tests/test_graph_retrieval.py`(追加)

**Interfaces:**
- Consumes: LangChain `BaseTool.ainvoke(args, config=...)`
- Produces: `ToolRegistry.execute(tool_call, *, conversation_id=None, confirmed=False, trace_config: RunnableConfig | None = None)`

- [ ] **Step 1: 写失败测试**

```python
async def test_execute_forwards_config_to_tool(): ...      # fake tool 记录收到的 config["configurable"]["thread_id"]
async def test_retrieve_node_passes_config_to_query_faq(): ...  # fake query_faq 收到 config
```

- [ ] **Step 2: 跑测试确认失败** — FAIL

- [ ] **Step 3: 实现** — `trace_config is None` 时走原调用路径(零行为变化);节点把注入的 `config` 原样传入。

- [ ] **Step 4: 跑测试确认通过** — PASS;全量零回归。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/tools/registry.py app/graph/nodes/agent.py app/graph/nodes/retrieval.py app/graph/nodes/after_sales.py tests/test_tool_registry.py tests/test_graph_retrieval.py dev-notes/ch09.md
git commit -m "feat(ch09): 工具与检索调用透传 trace 配置"
```

---

### Task 12: 评估趋势流水线

**Files:**
- Modify: `evals/run_rag_eval.py`(新增 `run_trend`)
- Create: `app/jobs/eval_trend.py`
- Modify: `app/core/jobs.py`(注册 `eval-trend`)
- Create: `app/api/routes_eval_runs.py`(或并入 `routes_review.py`,`/api/review/eval-runs`)
- Modify: `app/main.py`(路由 + 可选定时器)
- Modify: `app/core/config.py`(`eval_interval_hours`)
- Test: `tests/test_eval_trend.py`

**Interfaces:**
- Consumes: `rag_metrics`、`_search`、`judge_answer`;`EvalRunRepo`(Task 1)
- Produces:
  - `async def run_trend(session_factory) -> dict`:`{"recall_at_k","mrr","faithfulness","detail","dataset_size","skipped"}`
  - `app/jobs/eval_trend.py::run_eval_trend(session_factory, settings, *, triggered_by: str) -> dict`
  - `GET /api/review/eval-runs?limit=20` → `{"items":[{..., "delta":{...}, "declining":[...]}]}`(最新在前,delta 相对上一轮)

- [ ] **Step 1: 写失败测试**

```python
async def test_run_trend_computes_metrics_with_fakes(monkeypatch): ...  # 替换检索/裁判 → 指标与 detail 正确
async def test_run_trend_raises_when_all_generations_fail(monkeypatch): ...
async def test_eval_runs_api_delta_and_declining(): ...                 # 两轮 mrr 下滑 → declining 含 mrr
async def test_eval_runs_api_empty(): ...                               # 空表 → items []
```

- [ ] **Step 2: 跑测试确认失败** — FAIL

- [ ] **Step 3: 实现** — `run_trend` 只跑 `GRADED_BUCKETS` + hybrid_rerank;忠实度用轻量 `_faith_one`(生成 + `judge_answer`);全失败抛 `RuntimeError("趋势评估无可评分样本")`;作业插表;定时器仅生产形态且 `eval_interval_hours > 0`,循环 `await asyncio.sleep(...)` 后 `job_runner.start("eval-trend")`,`JobBusyError` 记 INFO 跳过。

- [ ] **Step 4: 跑测试确认通过** — PASS;全量零回归。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add evals/run_rag_eval.py app/jobs/eval_trend.py app/core/jobs.py app/api/routes_review.py app/main.py app/core/config.py tests/test_eval_trend.py dev-notes/ch09.md
git commit -m "feat(ch09): 评估趋势流水线与轮次接口"
```

---

### Task 13: 意图成本接口与命令行脚本

**Files:**
- Create: `app/services/intent_cost.py`
- Modify: `app/api/routes_review.py`(`GET /api/review/intent-cost`)
- Create: `scripts/langfuse_intent_cost.py`
- Test: `tests/test_intent_cost.py`

**Interfaces:**
- Consumes: `get_client()`(Task 10)
- Produces:
  - `aggregate_intent_rows(rows: list[dict]) -> list[dict]`,`[{"intent","tokens","count","cost"}]` 按 tokens 降序
  - `async def fetch_intent_cost(client, days: int = 7) -> list[dict]`(先 `api.metrics.metrics`,4xx 回落 `api.legacy.metrics_v1.metrics`)
  - `GET /api/review/intent-cost?days=7` → `{"days":7,"items":[...],"configured": true}`;未配置 503

- [ ] **Step 1: 写失败测试**

```python
def test_aggregate_sums_tokens_and_dedups_traces(): ...      # 同 trace 多行 → 计数 1
def test_aggregate_ignores_rows_without_intent_tag(): ...
async def test_endpoint_503_when_langfuse_disabled(): ...
async def test_endpoint_returns_sorted_rows_with_fake_client(): ...
```

- [ ] **Step 2: 跑测试确认失败** — FAIL

- [ ] **Step 3: 实现** — 查询语句照 spec D7(`dimensions=[tags, traceId]`,`fromTimestamp/toTimestamp` 必填);服务端剥 `intent:` 前缀;`cost` 汇总 `sum_totalCost`,缺失记 `None`。

- [ ] **Step 4: 跑测试确认通过** — PASS;全量零回归。

- [ ] **Step 5: 真机冒烟** — `uv run python scripts/langfuse_intent_cost.py --days 1`,对着 Task 10 的冒烟对话,输出里 `商品咨询/其他` 等意图 token 非零;为零则按 spec 风险节排查(先查 tags 是否落到 observation 行)。

- [ ] **Step 6: 追记 dev-notes 并提交**

```bash
git add app/services/intent_cost.py app/api/routes_review.py scripts/langfuse_intent_cost.py tests/test_intent_cost.py dev-notes/ch09.md
git commit -m "feat(ch09): 按意图汇总 token 花销的接口与脚本"
```

---

### Task 14: 置信度阈值校准

> 数据类任务:以评估集实跑产物为准,不写断言库测试。

**Files:**
- Create: `evals/_calibrate_evidence_confidence.py`
- Modify: `app/core/config.py`(用校准结果回填 `evidence_confidence_threshold` 默认值与注释)
- Modify: `.env.example`
- Test: 产物 `data/evidence_confidence_calibration.json`

**Interfaces:**
- Consumes: `compute_evidence_confidence`;`evals/run_rag_eval.py` 的 `_search`/`load_cases`/`rerank_candidates` 路径
- Produces: 脚本 `main() -> int`;JSON `{"meta","distribution":{"answerable","absent"},"scan","recommended":{"threshold","youden_j"},"tool_gate_blocked"}`

- [ ] **Step 1: 实现脚本** — 按 spec D10 四步:绕工具闸拿原始 ranked → 模拟工具闸(`top1 < settings.rerank_refusal_threshold` 记 blocked)→ 放行子集算 confidence → 扫描 τ∈[0.05,0.95] 取 Youden J 最大;并发 5;`ensure_ascii=False` 原子写。

- [ ] **Step 2: 跑校准**

```bash
NO_PROXY='*' no_proxy='*' uv run python evals/_calibrate_evidence_confidence.py
```

Expected: 打印两桶分布、推荐 τ、被工具闸提前拦掉的可答题数;落 JSON。

- [ ] **Step 3: 判定达标并回填** — D_oob 误放 ≤ 1/10 且可答误拒 ≤ 1/50(分母为工具闸放行后的题)→ 把推荐 τ 写进 `Settings.evidence_confidence_threshold` 默认值与 `.env.example` 注释(注明「2026-11-11 校准,产物 data/evidence_confidence_calibration.json」);不达标 → 原样记录数字到 dev-notes,停下来问用户,不擅自改目标或权重。

- [ ] **Step 4: 回归** — `uv run pytest -q` 全绿(阈值变化可能影响既有闸相关用例,若有失败先判断是否用例写死了旧阈值,写死则改为读 settings)。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add evals/_calibrate_evidence_confidence.py app/core/config.py .env.example data/evidence_confidence_calibration.json dev-notes/ch09.md
git commit -m "feat(ch09): 证据置信度阈值评估集校准"
```

---

### Task 15: 前端(Vibe Coding)

**Files:**
- Create: `app/static/review.html`
- Modify: `app/static/index.html`(👎 接后端)
- Modify: `app/main.py`(`GET /review` FileResponse)

- [ ] **Step 1: 实现 `/review` 页** — 沿用 `kb.html` 顶部令牌与卡片样式;三块:统计条、待审队列表格(点击行展开详情:用户原话列表 + 召回片段卡片:角标/分数/原文;答案 textarea + 通过/驳回)、评估趋势(每指标一行,最近两轮 delta,下跌红色)+ 意图成本表。全部走 `/api/review/*`,失败时区块内显示错误文案不白屏。

- [ ] **Step 2: 接 👎** — `mountFeedback` 的 down 点击改调 `POST /api/feedback {conversation_id, question: ai.userText}`;成功 `note.textContent = "已反馈,我们会补充知识"`;失败 `note.textContent = "反馈提交失败,请稍后再试"` 且按钮不锁定、允许重点。👍 保持纯前端「已反馈」。

- [ ] **Step 3: 手工验收** — 起服务打开 `/review`:列表/详情/通过/驳回/趋势/成本六块都能渲染;聊天页点 👎 后刷新 `/review` 能看到该问题。

- [ ] **Step 4: 追记 dev-notes 并提交**

```bash
git add app/static/review.html app/static/index.html app/main.py dev-notes/ch09.md
git commit -m "feat(ch09): 审核后台页与聊天页点踩接后端"
```

---

### Task 16: 部署编排、文档与六条验收

**Files:**
- Create: `docker-compose.langfuse.yml`
- Modify: `.env.example`(langfuse 三键 + flywheel/eval 配置)
- Modify: `README.md`(ch09 段:部署、建表、验收命令、测试命令)
- Create: `data/evidence_confidence_calibration.json`(Task 14 产物,入库作证据)
- Modify: `dev-notes/ch09.md`(finish 段)

- [ ] **Step 1: compose 文件** — 基于官方 v4 compose,镜像全部加 `docker.m.daocloud.io/` 前缀;`langfuse-web` 映射 `3000:3000`,其余不映射宿主;`LANGFUSE_INIT_ORG_ID/PROJECT_ID/USER_EMAIL/USER_PASSWORD/PROJECT_PUBLIC_KEY/PROJECT_SECRET_KEY` 给固定值,与 `.env.example` 一致;`TELEMETRY_ENABLED: false`;文件头注释写「换回官方源」与「端口占用」两条。

- [ ] **Step 2: 起栈并验健康**

```bash
docker compose -f docker-compose.langfuse.yml up -d
docker compose -f docker-compose.langfuse.yml ps
```

Expected: 六个容器 healthy/up;`http://localhost:3000` 可打开且已存在项目。

- [ ] **Step 3: 跑六条验收并逐条记录命令与结果**

1. 任意请求展开完整链路(节点/LLM/工具/证据/token/耗时);
2. 知识库外问题 → 兜底话术 + 待审队列出现(详情有原话 + 召回片段);
3. 审核通过 → 同问再答对;
4. 聊天页 👎 → 问题池 `user_feedback` → 待审队列出现;
5. 意图 token 汇总(页面 + 脚本);
6. 评估流水线跑两轮 → 趋势页可见对比(`POST /api/jobs` 起 `eval-trend` 两次)。

- [ ] **Step 4: 写 README 与 `.env.example`** — 建表命令、compose 起停、验收 curl 片段(中文 body 走文件,沿用 ch02 段约定)、测试命令。

- [ ] **Step 5: finish 留痕并提交**

```bash
git add docker-compose.langfuse.yml .env.example README.md dev-notes/ch09.md
git commit -m "docs(ch09): 部署编排与六条验收记录"
```

---

## Self-Review 记录

- **Spec 覆盖**:D1→T16;D2/D3/D4/D6→T10;D5→T10;D7→T13;D8/D10→T2/T4;D9→T3;D11→T9;D12→T6/T7;D13/D14→T6;D15→T8;D16→T12;D17→T15;D18→T4/T7/T10/T12/T16;D19→T11;D20→T1/T16。spec §7 数据类验证 → T6/T10/T13/T14。无遗漏。
- **Review Focus 落点**:①无 Langfuse(全章各任务均以「不注入即 no-op」为默认,测试全程不配置)→ T10 显式用例;②向量化失败回滚 → T8;③旧数据 NULL → T8 详情 + T9 回捞用例;④并发落池 → T6 单飞锁用例;⑤驳回后复现 → T6 合并用例。
- **类型一致性**:`retrieved_chunks`/`matched_review_id`/`evidence_confidence`/`FlywheelProcessor`/`run_trend`/`create_review_router`/`create_feedback_router` 在任务间命名一致;`snapshot_evidence` 返回 None 的语义在 T2/T5/T9 三处一致。
- **比例**:计划以签名为准,代码块只给测试断言与必要查询形状。
