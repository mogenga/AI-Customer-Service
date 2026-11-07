# ch07 会话上下文管理 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 ch02 一刀切滑窗升级为三层上下文(原文/半压/分段梗概)+ 后台异步摘要 + 预算自检 + log 可观测 + 前端多会话侧栏。

**Architecture:** checkpoint(state.messages)是三层切分的账本,DB(messages 表,只落 user+assistant 终稿)提供锚点 id 与持久事实源;图内新节点 `assemble_ctx` 每轮对齐/切层/降级/触发后台摘要,产出 `ctx_summary`/`model_history`/`ctx_meta` 三键;agent/resolve/intent 吃组装产物,完整历史与精简版双轨互不影响。

**Tech Stack:** LangGraph State(add_messages + InMemorySaver)、langchain_core trim_messages、tiktoken cl100k、SQLAlchemy async + MySQL、FastAPI。

**Spec:** `docs/superpowers/specs/2026-10-31-ch07-context-management-design.md`(D1–D18 决策编号在计划中直接引用;执行者两个文件都读)。

## Global Constraints

- token 口径全链路唯一:cl100k,入口只有 `app/core/tokens.py::count_tokens`(spec D9);禁止在任务里另起 tiktoken 调用。
- messages 表只落两种行:user 原话、无 tool_calls 且正文非空的 assistant 终稿(spec D1);ToolMessage/空正文 AI 从此不落库。
- 层 2 渲染产物只含 Human/AI 文本消息,绝不出现 ToolMessage 对象或 tool_calls(spec D6)。
- 级联日志文案逐字(spec D17):`层1 降级 {X}→{Y}` / `summary trigger 层2 约 {N} token > 预算 {M}` / `summary done 第{N}段 覆盖({from}..{upto}) 耗时{ms}ms` / `summary skip 会话已在摘要中` / `summary fail: {err}` / `上下文预算不足:滑窗 {history} < 最小一轮 {need},历史将装不下一轮,请调大 MODEL_CONTEXT_WINDOW 或调小预留`。
- 演示配置复算神圣:18000/2000/2000/3/1200/5 → history=5650、layer1=`int(5650*0.7)`=3954(浮点截断)、layer2=1695(spec D7)。
- 摘要提示词 = spec §5 文本逐字,常量名 `SUMMARY_SYSTEM_PROMPT`。
- 每任务完成即 commit(feat/fix/refactor + 范围);测试命令统一 `NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run pytest ...`。
- 集成测试打 `@pytest.mark.integration` + `session_factory` fixture(MySQL 未启动自动 skip);跑集成测试前先 apply `sql/ch07-ddl.sql` 与 `sql/ch07-layers.sql`。
- 注释/文档中文,风格随仓库(docstring 讲裁定与契约)。

## Review Focus

1. **部分保存后的对齐**:进程内崩溃 → DB 多出 checkpoint 没有的整轮,下轮对齐不得错位也不得丢历史——期望旧行为:DB 超前尾按 DB 内容入层,checkpoint 超前尾作 in-flight(Task 5 测试钉)。
2. **层 2 类型纯度**:半压列表混入 ToolMessage 会让兼容上游 400——期望:渲染后逐项 isinstance 只剩 Human/AI(Task 6 测试钉)。
3. **单飞守卫挂死**:摘要外呼 hang 住 → 守卫不释放、层 2 永久超预算——期望:超时记 fail 并释放,下轮可重新触发(Task 7 测试钉)。
4. **老会话脏数据**:ch02–06 的 role='tool' 行与 content NULL 的 assistant 行——期望:读取侧过滤,不参与对齐渲染(Task 4 测试钉)。
5. **预算浮点截断**:round(5650*0.7)=3955 而验收要 3954——期望:int() 截断 + 层 2 取余数,单测锁死(Task 3 测试钉)。

---

### Task 1: 配置键、DDL 拆分与 ORM

**Files:**
- Modify: `app/core/config.py`(ch07 配置段)、`app/db/models.py`(ConversationORM 三列 + 新 ORM)、`sql/ch07-ddl.sql`(只留第一段)
- Create: `sql/ch07-layers.sql`(第二段原样搬)
- Test: `tests/test_config.py`、`tests/test_orm_models.py`

**Interfaces:**
- Produces(Settings 新字段,后续全部任务消费):`model_context_window:int=65536`、`max_output_tokens:int=2000`、`max_user_input_tokens:int=2000`、`tool_result_max_tokens:int=1200`、`rerank_top_k:int=5`、`layer1_ratio:float=0.7`、`system_reserve_tokens:int=900`、`evidence_item_reserve_tokens:int=230`、`summary_reserve_tokens:int=900`、`safety_margin_tokens:int=1800`、`summary_timeout_seconds:float=60.0`、`log_file:str=""`;删除字段 `history_token_budget`。
- Produces(ORM):`ConversationORM.summary: Mapped[str|None]`(Text nullable)、`summary_upto_msg_id`/`layer1_from_msg_id: Mapped[int|None]`(BIGINT unsigned nullable);`ConversationSummaryORM`(表 `conversation_summaries`,列 id/conversation_id/seq(INT)/from_msg_id/upto_msg_id(BIGINT unsigned)/content(Text)/created_at,UniqueConstraint(conversation_id,seq) 名 `uk_conv_seq`,索引 (conversation_id,upto_msg_id) 名 `idx_conv_upto`)。

- [ ] **Step 1: 写失败测试**——`test_config.py` 增:`test_ch07_budget_defaults`(Settings(**必填三元组) 后逐字段断言上表默认值);`test_orm_models.py` 增:`test_conversation_summary_orm_columns`(表名/列名/unique key 名逐字断言)、`test_conversation_new_columns`(三列可空)。删除断言:`grep history_token_budget tests/` 清零。
- [ ] **Step 2: 跑测试确认失败**:`... pytest tests/test_config.py tests/test_orm_models.py -v` → FAIL(字段不存在)。
- [ ] **Step 3: 实现**:config 增删字段(带 ch07 注释段);DDL 按现文件两段拆开,`ch07-ddl.sql` 只留 conversations 加两列段,`ch07-layers.sql` 放 layer1_from + 建表段(内容照抄用户给的,不改列名);models.py 对齐 DDL。
- [ ] **Step 4: 跑测试通过**;然后 apply DDL 到本地库(库在跑才做,不在跑记录到任务报告):`mysql -h127.0.0.1 -P3307 -uroot -pcs_root_2026 ai_customer_service < sql/ch07-ddl.sql` 与 `< sql/ch07-layers.sql`,后 `SHOW COLUMNS FROM conversations LIKE '%msg_id%'` 验两列、`SHOW TABLES LIKE 'conversation_summaries'` 验表。
- [ ] **Step 5: Commit** `feat(ch07): 配置键与分层 DDL/ORM`。

### Task 2: 唯一 token 估算器 + 文件日志

**Files:**
- Create: `app/core/tokens.py`、`app/core/logsetup.py`
- Test: `tests/test_core_infra.py`

**Interfaces:**
- Produces:`count_tokens(text: str) -> int`(cl100k,编码器 lru_cache);`setup_logging(log_file: str) -> None`(空串 no-op;否则 root logger 挂 RotatingFileHandler(log_file, maxBytes=10_000_000, backupCount=5, encoding="utf-8"),level INFO,格式 `%(asctime)s %(levelname)s %(name)s: %(message)s`,幂等——重复调用不加重复 handler)。

- [ ] **Step 1: 失败测试**:`test_count_tokens_chinese`(`count_tokens("订单1001的耳机能退吗")>0` 且同文本两次调用相等);`test_setup_logging_noop_on_empty`(tmp_path 下不产文件);`test_setup_logging_writes_file`(传 tmp 文件路径,logging.getLogger("t").info 后文件存在且含内容;二次调用 handler 数不变)。
- [ ] **Step 2: 跑失败** → ImportError。
- [ ] **Step 3: 实现**(估算器实现从 `app/services/trimmer.py::_default_counter` 迁移,trimmer 本任务不动——它还在被 agent/graph_service 引用,Task 10 才退役)。
- [ ] **Step 4: 跑通过**。
- [ ] **Step 5: Commit** `feat(ch07): 唯一 token 口径与 app.log 文件日志`。

### Task 3: 预算模块(窗口倒推 + 启动自检)

**Files:**
- Create: `app/services/context_budget.py`
- Test: `tests/test_context_budget.py`

**Interfaces:**
- Consumes:Task 1 Settings 字段、Task 2(本模块不 count,纯算术)。
- Produces:
```python
@dataclass(frozen=True)
class HistoryBudget:  history: int;  layer1: int;  layer2: int
def compute_history_budget(settings) -> HistoryBudget
def is_insufficient(settings) -> bool          # history < settings.max_user_input_tokens
def budget_report(settings) -> str             # 单行:窗口/各预留/滑窗/层1/层2
def insufficiency_message(settings) -> str     # D17 逐字文案
```
- 公式(spec D7,勘误后):`history = window − max_output − max_input − steps×tool_result − system_reserve − rerank_top_k×evidence_item − summary_reserve − safety_margin`;`layer1 = int(history × layer1_ratio)`(int 截断,不 round);`layer2 = int(history × (1 − layer1_ratio))`(双侧截断;实现者裁定:验收钉死 3954+1695=5649≠5650,「余数」表述是 spec 笔误,数字神圣)。

- [ ] **Step 1: 失败测试**——核心一枚:
```python
def test_demo_config_recursion():
    s = _settings(model_context_window=18000, max_output_tokens=2000, max_user_input_tokens=2000,
                  agent_max_steps=3, tool_result_max_tokens=1200, rerank_top_k=5)
    b = compute_history_budget(s)
    assert (b.history, b.layer1, b.layer2) == (5650, 3954, 1695)   # 3954 = int(5650*0.7) 浮点截断
```
加:默认配置 history>0 且 is_insufficient 为 False;window=6000(其余默认)→ is_insufficient True 且 insufficiency_message 含「上下文预算不足」与「6000」外的实际滑窗数;budget_report 含「层1」「层2」字样。
- [ ] **Step 2: 跑失败** → ModuleNotFoundError。
- [ ] **Step 3: 实现纯函数**。
- [ ] **Step 4: 跑通过**。
- [ ] **Step 5: Commit** `feat(ch07): 上下文预算倒推与启动自检判据`。

### Task 4: ContextStore(协议 + MySQL 实现 + 内存假)

**Files:**
- Create: `app/services/context_store.py`(协议+数据类+InMemory 实现)、`app/services/context_store_mysql.py`
- Test: `tests/test_context_store.py`(integration)

**Interfaces:**
- Consumes:Task 1 ORM。
- Produces(后续 summarizer/节点任务消费,签名逐字):
```python
@dataclass(frozen=True)
class ContextRow:  msg_id: int;  role: str;  content: str          # role ∈ {"user","assistant"}
@dataclass(frozen=True)
class ContextSnapshot:
    summary_upto: int | None;  layer1_from: int | None
    summary: str                    # 投影全文,无 = ""
    rows: list[ContextRow]
class ContextStore(Protocol):
    async def load_context(self, conversation_id: str) -> ContextSnapshot: ...
    async def save_layer1_from(self, conversation_id: str, msg_id: int) -> None: ...
    async def append_summary(self, conversation_id: str, from_msg_id: int, upto_msg_id: int, content: str) -> int: ...  # 返回 seq
class InMemoryContextStore:   # 同协议;dict 存储,单测/摘要器测试用
class MysqlContextStore:
    def __init__(self, session_factory) -> None
```
- `load_context` 行过滤(RR4):`role=='user' OR (role=='assistant' AND content IS NOT NULL AND content <> '')`,按 id 升序;`append_summary` 单事务:seq = `COALESCE(MAX(seq),0)+1`(同会话)→ INSERT → 读全部段落按 seq 拼 `\n\n` → `UPDATE conversations SET summary=:投影, summary_upto_msg_id=:upto` → 返回 seq。`save_layer1_from` 单 UPDATE。不存在的会话:load 返回全空 snapshot,save/append 抛 ValueError。

- [ ] **Step 1: 失败测试**(integration;先手工 INSERT 会话与消息,含一条 role='tool' 行与一条 content=NULL 的 assistant 行):`test_load_filters_tool_and_null_rows`(过滤后只剩 user+正文 assistant);`test_append_summary_seq_projection_and_anchor`(两次 append → seq 1,2;summary 列 = 两段 `\n\n` 拼接;summary_upto=第二段 upto);`test_save_layer1_from_roundtrip`;InMemory 版同三例(无 DB,任何环境跑)。无锚点的新会话 → snapshot 全零值。
- [ ] **Step 2: 跑失败**。
- [ ] **Step 3: 实现三件**。
- [ ] **Step 4: 跑通过**(MySQL 没跑则集成例 SKIP,内存例必须绿)。
- [ ] **Step 5: Commit** `feat(ch07): 会话上下文仓储(锚点/投影/分段摘要)`。

### Task 5: 组装器·对齐与切层(纯函数)

**Files:**
- Create: `app/services/context_assembler.py`
- Test: `tests/test_context_assembler.py`

**Interfaces:**
- Consumes:Task 2 count_tokens、Task 4 数据类。
- Produces(本任务只做对齐+切层;渲染/降级/触发 Task 6):
```python
KEEP_CHARS = 60; TOOL_KEEP_TOKENS = 100        # 渲染阈值常量放本模块,Task 6 用

@dataclass
class BandItem:  msg: BaseMessage;  msg_id: int
@dataclass
class AssembleResult:
    ctx_summary: str
    model_history: list[BaseMessage]
    ctx_meta: dict                  # summary_upto/layer1_from/layer1_tokens/layer2_tokens/demoted/summary_fired
    layer1_from_new: int | None;  batch_text: str | None;  batch_from: int;  batch_upto: int

def align(history: list[BaseMessage], rows: list[ContextRow]) -> tuple[list[BandItem], list[BaseMessage]]:
    """顺序对齐(D2):持久化种类(HumanMessage / 无 tool_calls 且正文非空的 AIMessage)按下标
    一一配对;带内非持久化消息(ToolMessage/空正文AI)继承其后继持久化消息的 id;
    rows 有剩(DB 超前尾)按 role 转 Human/AI 文本消息入带;history 有剩(checkpoint 超前尾)
    = in-flight 原样返回。不比对文本内容。"""
def slice_layers(band: list[BandItem], summary_upto: int | None, layer1_from: int | None,
                 count=count_tokens) -> tuple[list[BandItem], list[BandItem], int, int]:
    """层2=(summary_upto, layer1_from],层1=id>layer1_from;返回 (层2, 层1, 层2tokens, 层1tokens)。
    锚点为 None → 层2空、全量层1。层1 tokens 含带内工具消息原文。"""
def assemble(history, snapshot: ContextSnapshot, budget: HistoryBudget, count=count_tokens) -> AssembleResult
```
- `assemble` 本任务形态:align → slice → `model_history = [层2占位原样] + 层1原文`(Task 6 替换层 2 占位为渲染)+ `ctx_meta` 填数;`layer1_from_new/batch_*` 恒 None(Task 6 填)。

- [ ] **Step 1: 失败测试**(全假消息,无 DB):
  - `test_align_pairs_in_order_and_carries_ids`:checkpoint [H1,A1,H2,A2,H3] × rows [1,2,3,4] → 带 [(H1,1),(A1,2),(H2,3),(A2,4)],in-flight [H3]。
  - `test_align_db_ahead_tail`(RR1):rows 多一对 → 尾对按 role 成文本消息入带,in-flight 空。
  - `test_align_tool_messages_inherit_following_id`:checkpoint [H,AI(tc),Tool,A] × rows [H,A] → Tool 的 id == A 的 id。
  - `test_slice_with_no_anchors_is_all_layer1`;`test_slice_cuts_by_anchors`(构造锚点使 [1,2] 层 2、[3,4] 层 1);`test_slice_tool_follows_its_turn`(锚点切在整轮边界时工具随轮走)。
  - `test_assemble_inmemory_degrade`:snapshot 空 → model_history == 全量 history 原样。
- [ ] **Step 2: 跑失败**。
- [ ] **Step 3: 实现 align/slice/assemble 骨架**。
- [ ] **Step 4: 跑通过**。
- [ ] **Step 5: Commit** `feat(ch07): checkpoint-DB 顺序对齐与锚点切层`。

### Task 6: 组装器·层 2 渲染、降级与触发判定

**Files:**
- Modify: `app/services/context_assembler.py`(assemble 补全)
- Test: `tests/test_context_assembler.py`(续)

**Interfaces:**
- Produces:`render_layer2(items: list[BandItem], count=count_tokens) -> list[BaseMessage]`——Human 原样;无 tool_calls AI 正文 >60 字截 `content[:60]+"……"`,否则原样;工具组(AI(tool_calls) 及其后紧邻 ToolMessage)折成**一条** AI 文本:首行 `[客服调用工具 <name1、name2>]`,每条工具结果一行(`≤TOOL_KEEP_TOKENS`:`[工具结果] <原文>`;超出:`[工具结果约 {n} token 已省略]`);孤立 ToolMessage 同规则自成一条 AI 行。降级(spec D4/D17):层 1 tokens > budget.layer1 → 按整轮(Human 起界)批退最老轮,`layer1_from_new = 该轮最后一条 msg_id`,至装下或只剩一轮止。触发:降级后层 2 tokens > budget.layer2 → `batch_text = "\n".join(用户:/客服: 行)`、`batch_from = 层2最小 msg_id`、`batch_upto = 现行 layer1_from`;`summary_fired` 只表判定,起任务归 Task 8 节点。

- [ ] **Step 1: 失败测试**:
  - `test_render_layer2_type_purity`(RR2):含 Human/AI(正文)/AI(tc)+2 Tool 的层 2 → 渲染输出每项 `isinstance(m,(HumanMessage,AIMessage))` 且无 tool_calls;长正文截 60+「……」;工具组一行含 `[客服调用工具 query_order]` 与 `[工具结果约` 字样;短工具结果保留原文。
  - `test_demote_moves_anchor_in_whole_turns`:层 1 三轮、预算只装两轮 → `layer1_from_new == 第一轮最后一条 msg_id`,model_history 里首轮变层 2 形态;预算只装半轮 → 只退到剩一轮,不再退。
  - `test_no_demotion_within_budget`:装得下 → `layer1_from_new is None`(spec 验收 3:压缩是成本不是美德)。
  - `test_summary_trigger_only_over_budget`:层 2 tokens ≤ 预算 → `batch_text is None`;超 → batch_* 齐且 batch_text 含用户原话与 `[客服调用工具`。
- [ ] **Step 2: 跑失败**。Step 3: 补 render/降级循环/触发判定,assemble 收口。Step 4: 跑通过(含 Task 5 全部旧例)。
- [ ] **Step 5: Commit** `feat(ch07): 层2半压渲染与降级/摘要触发判定`。

### Task 7: 摘要器(提示词 + 后台单飞任务)

**Files:**
- Create: `app/services/summarizer.py`
- Test: `tests/test_summarizer.py`

**Interfaces:**
- Consumes:Task 2 count_tokens、Task 4 ContextStore/InMemoryContextStore、Task 1 settings.summary_timeout_seconds。
- Produces:
```python
SUMMARY_SYSTEM_PROMPT = """(spec §5 五行规则逐字)"""
class Summarizer:
    def __init__(self, llm: BaseChatModel, store: ContextStore, settings: Settings) -> None
    def kick_off(self, conversation_id: str, batch_text: str, from_msg_id: int, upto_msg_id: int,
                 old_summary: str, *, est_tokens: int, layer2_budget: int) -> bool   # False=单飞占用已 skip
```
- 提示词输入:`[System(SUMMARY_SYSTEM_PROMPT), Human(("【旧梗概(背景,勿复述)】\n"+old_summary+"\n\n" if old_summary else "")+"【待压缩对话】\n"+batch_text)]`;`_run` 内 `asyncio.wait_for(llm.ainvoke(...), settings.summary_timeout_seconds)`,文本 strip 后落表;单飞 = 实例内 `set[str]`,finally 必释放。日志按 D17 五态,`trigger/start/done/skip/fail` 全走 `logging.getLogger("app.services.summarizer")`。

- [ ] **Step 1: 失败测试**(fake LLM 回固定梗概文本;InMemoryContextStore):
  - `test_kick_off_runs_task_and_advances_store`:kick_off True;`await asyncio.gather(挂起任务)`(实例持 `_tasks` 集合或暴露 `await summarizer.wait_done()` 辅助——选后者,实现简单)→ store 段落 seq=1、投影更新、summary_upto=upto;日志文案含 `summary done 第1段`。
  - `test_skip_when_inflight`(RR3):wait_done 未 await 前二次 kick_off → False,日志含 `summary skip 会话已在摘要中`;首任务完成后 store 只有一段。
  - `test_fail_logs_and_releases`(RR3):fake LLM 抛异常 → 日志含 `summary fail:`,再次 kick_off 返回 True(守卫已释放)。
  - `test_timeout_counts_as_fail`:fake LLM `asyncio.sleep(99)` → wait_for 到点,断言同 fail 路径(settings.summary_timeout_seconds=0.01)。
  - `test_prompt_contract`:捕获 fake LLM 收到的 messages,断言 System 含「没出现的内容一个字不许编」、Human 含旧梗概背景段与批次文本。
- [ ] **Step 2: 跑失败**。Step 3: 实现。Step 4: 跑通过。
- [ ] **Step 5: Commit** `feat(ch07): 后台异步摘要器(单飞+超时+全留痕)`。

### Task 8: assemble_ctx 节点 + State/builder/服务层接线

**Files:**
- Modify: `app/graph/state.py`(三键)、`app/graph/builder.py`、`app/services/graph_service.py`
- Create: `app/graph/nodes/context.py`
- Test: `tests/test_graph_context.py`(新)、`tests/test_graph_service.py`、`tests/test_graph_builder.py`(随改)

**Interfaces:**
- Consumes:Task 3/4/5/6/7 全部产物。
- Produces:
  - State 新键(`ChatGraphState` 尾部追加,无 reducer):`ctx_summary: str`、`model_history: list[BaseMessage]`、`ctx_meta: dict`(docstring 记「二十三键」)。
  - `make_assemble_ctx(ctx_store: ContextStore | None, settings: Settings, summarizer: Summarizer | None)` → 节点 `assemble_ctx(state, config) -> dict`:读 snapshot(ctx_store None → 空 snapshot)→ `assemble(...)` → `layer1_from_new` 非 None 则 `save_layer1_from`(try/except warn,best-effort)→ `batch_text` 非 None 且 summarizer 非 None 则 `kick_off(..., old_summary=ctx_summary, est_tokens=ctx_meta["layer2_tokens"], layer2_budget=budget.layer2)` → 返回三键 + 一行 `[ctx:assemble]` INFO(边界/两 层 tokens/降级/触发)。异常不炸图:整体 try/except warn 后返回「三键空值」退化(同预处理纪律)。
  - `build_graph(..., ctx_store=None, summarizer=None)`;节点注册 `assemble_ctx`,`START→assemble_ctx→resolve_ctx`(拓扑注释同步)。
  - graph_service:重灌种子 `seed = list(await self.store.get_history(cid))`(trim_history 调用删除);chat_input 增 `"ctx_summary": ""、`"model_history": []`、`"ctx_meta": {}`。
- [ ] **Step 1: 失败测试**:
  - `test_assemble_node_degrades_without_store`:InMemory 图(store=None)两轮对话 → 第二轮 `ctx_meta` 存在、`model_history` == 首轮消息+本轮前原文(全层 1)、回复正常。
  - `test_assemble_node_demotes_and_fires_summary`:FakeContextStore(InMemoryContextStore 加可注入锚点)+ 层 1 预算调小(Settings 注入)→ 断言 save_layer1_from 被调、summarizer fake 的 kick_off 收到正确 batch_from/upto。
  - `test_assemble_node_never_raises`:ctx_store.load_context 抛异常 → 图照常走完,三键空值。
  - `test_graph_service_seed_is_untrimmed`:重启形态(store 有历史、checkpointer 空)→ 图收到完整历史(不再 3000 截断)。
  - builder 拓扑测试补 assemble_ctx 首站断言。
- [ ] **Step 2: 跑失败**。Step 3: 实现四处。Step 4: 跑通过(全量 `pytest -q` 允许 test_graph_agent/preprocess 红到 Task 9/10 修——本任务先只修本任务面)。
- [ ] **Step 5: Commit** `feat(ch07): assemble_ctx 节点与三键接线`。

### Task 9: preprocess 接组装产物(history_ctx)

**Files:**
- Modify: `app/graph/nodes/preprocess.py`
- Test: `tests/test_graph_preprocess.py`(随改)

**Interfaces:**
- Consumes:state 三键。
- Produces:`_build_prompt_input(state, system, window)` 改源:`model_history`(不再读 messages);历史段前加梗概段——`ctx_summary` 非空时 `parts` 首插 `"早期对话梗概:\n" + ctx_summary`;窗口滑窗语义不变(6/4)。两 resolve 变体与 classify_intent 节点签名加 `config: RunnableConfig`(取 thread_id);resolve 两个实现里各打一行 history_ctx(D10):`[ctx:history_ctx] thread=… summary=<投影或->` + 滑窗逐条(`#k 角色: 内容`,与 prompt 历史段同文)。

- [ ] **Step 1: 失败/改造测试**:既有 resolve/intent 用例的 state 从 `messages` 改喂 `model_history`+`ctx_summary`;新增 `test_history_ctx_logged_with_summary`(caplog 断言 `[ctx:history_ctx]`、含梗概文与窗口行)、`test_history_ctx_logged_on_plain_resolve`(无 LLM 透传形态也打——闲聊/兜底轮可观测的根)。
- [ ] **Step 2: 跑失败**。Step 3: 改实现。Step 4: 跑通过。Step 5: Commit `feat(ch07): 预处理吃组装产物并留痕 history_ctx`。

### Task 10: agent 改造(纯净 system/背景块/滑窗兜底/工具截断/model_ctx)+ trimmer 退役

**Files:**
- Modify: `app/graph/nodes/agent.py`、`app/graph/prompts.py`(仅注释)
- Delete: `app/services/trimmer.py`、`tests/test_trimmer.py`
- Test: `tests/test_graph_agent.py`(随改)

**Interfaces:**
- Consumes:state 三键、Task 2 count_tokens、`langchain_core.messages.utils.trim_messages`。
- Produces(agent 内部,步 2+ 同形):
  - `_system_prompt(state)` 摘掉 `_evidence_block/_order_block` 拼接,三路返回纯人设。
  - `_context_block(state) -> str`:梗概(`## 早期对话梗概(背景,供参考)\n{ctx_summary}`)+ `_evidence_block(evidence)` + `_order_block(state)` 按. join("\n\n");空 → `""`。
  - 模型输入 = `[System(_system_prompt)] + trim_messages(model_history, max_tokens=budget.history, strategy="last", start_on="human", token_counter=共享)` + `[Human(user_message)]` + (`[Human(_context_block)]` 非空时)+ `turn_messages[1:]`(本轮在途);末尾过 `_sanitize_orphan_tool_calls`(保留)。
  - tools 节点:工具结果落 ToolMessage 前 `tool_result_max_tokens` 截断——`estimate = int(len(text) * limit / count_tokens(text))`,`text[:estimate] + "…[截断]"`。
  - astream 前打 model_ctx(D10):一行头(`[ctx:model_ctx] thread=… route=… summary_chars=… window_msgs=… window_tokens=… total_est=…`)+ `\nsummary=<全文>` + 逐条 `#k 角色: 内容`(实际发出的 history+block+在途全部)。
- [ ] **Step 1: 失败/改造测试**:
  - `test_system_prompt_has_no_evidence_block`(caplog/字符串断言三路);
  - `test_context_block_attached_after_user_message`:fake LLM 捕获输入 → 顺序 `[System, …history…, Human(本轮), Human(背景块)]`,背景块含梗概文与 `[1] Q:`;业务路无块时无第二条 Human;
  - `test_react_tail_appended_after_block`:turn_messages 带 AI(tc)+Tool → 输入尾部含该 Tool,位置在背景块后;
  - `test_model_ctx_logged`(caplog 含 `[ctx:model_ctx]` 与逐条行);
  - `test_tool_result_truncated`(RR:构造超 `tool_result_max_tokens` 的 fake 工具返回,断言 ToolMessage 文本以 `…[截断]` 结尾且 count_tokens ≤ limit);
  - `test_trim_messages_floor`:model_history 注超预算巨轮 → 输入 history 段从某 Human 起步且首条非 Tool。
- [ ] **Step 2: 跑失败**。Step 3: 改 agent.py;删 trimmer 及其测试,`grep -rn "trimmer\|trim_history" app/ tests/` 清零。Step 4: 全量 `pytest -q` 绿(此处起全仓必须绿)。Step 5: Commit `feat(ch07): agent 吃三层组装产物,trimmer 退役`。

### Task 11: turn_log 落库过滤

**Files:**
- Modify: `app/graph/nodes/turn_log.py`
- Test: `tests/test_turn_log.py`(新,纯 fake store)

**Interfaces:**
- Produces:`_persistable(messages) -> list[BaseMessage]`:留 HumanMessage 与「无 tool_calls 且 `m.text` strip 非空」的 AIMessage;`log_turn` 持久化改走它,汇总日志加 `persisted=N/total=M`。

- [ ] **Step 1: 失败测试**:`test_persistable_filters_tool_and_bare_tool_calls`(RR+D1:含 Tool、AI(tc)、正文 AI、Human 的 turn → 只剩后二);`test_empty_reply_not_persisted`;`test_log_turn_uses_filter`(fake store 断言 append 收到过滤结果)。
- [ ] **Step 2: 跑失败**。Step 3: 实现。Step 4: 跑通过。Step 5: Commit `feat(ch07): 工具结果与空正文不再落 messages 表`。

### Task 12: 入口超长 400 + 证据截 top K + main 装配(日志/自检/新件)

**Files:**
- Modify: `app/api/routes_chat.py`、`app/graph/nodes/retrieval.py`、`app/main.py`、`.env`(LOG_FILE=log/app.log + ch07 键注释块)
- Test: `tests/test_chat_api.py`、`tests/test_app_assembly.py`、`tests/test_graph_retrieval.py`(随改)

**Interfaces:**
- Consumes:Task 1–8。
- Produces:`POST /api/chat` 入口第一件事:`count_tokens(req.message) > settings.max_user_input_tokens` → `HTTPException(400, f"消息过长(约 {toks} token,上限 {limit}),请拆开说")`(先于 ensure_conversation)。`retrieve_knowledge` 出参证据截 `results[:settings.rerank_top_k]`(spec D13:faq_top_k 管召回、rerank_top_k 管进上下文与前端 sources,角标 n 语义不变)。main:`setup_logging(settings.log_file)` 首行;生产形态(ctx_store=MysqlContextStore(session_factory),summarizer=Summarizer(get_chat_model(settings, temperature=0), ctx_store, settings);InMemory 形态两者 None);`build_graph(..., ctx_store=..., summarizer=...)`;create_app 收尾打 `[ctx:budget] {budget_report}` INFO,`is_insufficient` 则 ERROR `insufficiency_message`。

- [ ] **Step 1: 失败测试**:`test_chat_rejects_overlong_input`(fake app,消息长超 max_user_input_tokens → 400 且 detail 含「请拆开说」);`test_evidence_capped_to_rerank_top_k`(fake query_faq 回 10 条 → evidence/sources 只剩 5);`test_assembly_wires_context_nodes`(生产形态 create_app(settings 显式) → graph 节点含 assemble_ctx、budget INFO 出现;注入 chat_model 的单测形态 ctx_store 为 None——用 build_graph 返回图或 app.state 探针,随现有 test_app_assembly 手法)。
- [ ] **Step 2: 跑失败**。Step 3: 改四处 + .env。Step 4: 跑通过。Step 5: Commit `feat(ch07): 超长输入入口拒、证据截 top K 与生产装配`。

### Task 13: 多会话只读接口

**Files:**
- Create: `app/api/routes_conversations.py`
- Modify: `app/main.py`(engine 形态挂载,与 tickets/refunds 同组)
- Test: `tests/test_routes_conversations.py`(integration)

**Interfaces:**
- Consumes:Task 1 ORM、session_factory fixture。
- Produces:`create_conversations_router(session_factory, settings) -> APIRouter`
  - `GET /api/conversations?user_id=<str,缺省 guest>` → `{"items":[{"id":int,"preview":str,"summarized":bool,"created_at":iso,"updated_at":iso}]}`,updated_at DESC;preview = 该会话最早一条 user 消息 content 前 50 字(无消息 → "");summarized = `summary IS NOT NULL`。
  - `GET /api/conversations/{cid}/messages` → 404(会话不存在)/ `{"items":[{"role":"user"|"assistant","content":str,"created_at":iso}]}` 升序,只含 user 与正文非空 assistant(老 tool 行天然排除)。

- [ ] **Step 1: 失败测试**(integration,先种数据:两会话 + 消息 + 一会话带 summary):列表序/preview 截 50/summarized 标记;messages 过滤与 404;user_id 过滤。
- [ ] **Step 2: 跑失败**。Step 3: 实现 + 挂载。Step 4: 跑通过。Step 5: Commit `feat(ch07): 会话列表与历史回载只读接口`。

### Task 14: 前端多会话侧栏

**Files:**
- Modify: `app/static/index.html`(样式与脚本内聚单文件,随既有写法)

**Interfaces:**
- Consumes:Task 13 两接口;SSE meta 帧 conversation_id(既有)。
- Produces(功能契约,布局自由度归实现):左侧栏——「新对话」按钮 + 会话条目列表(新在前;首问预览;有梗概条目带「摘」徽标);点条目 = 停止当前流式(若在流式则禁点)→ 置 conversationId → `GET /api/conversations/{id}/messages` 渲染历史(user/assistant 气泡)→ 可继续聊;「新对话」= 清空视图与 conversationId(旧会话仍在侧栏);两接口任一失败 → 静默降级(侧栏隐藏或空态,聊天主流程零影响,不弹错)。

- [ ] **Step 1: 实现**(JS 函数 `loadSessions/switchSession/newSession`,fetch 失败 try/catch 吞掉)。
- [ ] **Step 2: 手工验证**:起服务(py 命令见 README 现行段),双会话对聊 → 侧栏两条、预览正确;切回旧会话历史回载;断网模拟(改 URL)不影响聊天。
- [ ] **Step 3: Commit** `feat(ch07): 前端会话侧栏(切换/回载/静默降级)`。

### Task 15: 摘要提示词评估集与 runner(纯 Prompt 走评估集,TDD 换形)

**Files:**
- Create: `evals/ch07_summary_cases.jsonl`(≥8 条)、`evals/run_ch07_eval.py`
- Test: 无单测——runner 自身带 `--summary-only` SKIP 形制,数据契约错误退出 2(沿 ch06 runner 形制,读其源码对齐)

**Interfaces:**
- Consumes:`SUMMARY_SYSTEM_PROMPT` + `Summarizer`(真模型 `get_chat_model(settings, temperature=0)`)。
- Produces:JSONL 字段 `case_id/background/transcript_lines/expect_contains/forbid_contains/min_chars/max_chars`;runner 逐例组 prompt(fake store 不落库,只评文本),确定性校验:expect_contains 全含、forbid_contains 全无、长度界;汇总 PASS 率,退出 0/1,数据错 2,`SUMMARY_SYSTEM_PROMPT` 缺 → `SKIP: app.services.summarizer.SUMMARY_SYSTEM_PROMPT 未实现` 退出 0。
- 用例设计要求(写进 jsonl 注释行外的 README 不必——文件本身够):覆盖报订单号+手机号、未解决问题、纯寒暄批次(期望输出接近空段/仅事实,expect_contains 留哨兵「无」则断言 len<min_chars 边界)、批次外诱饵(forbid_contains)、旧梗概背景不被复述(forbid 含背景独有词)。

- [ ] **Step 1: 写 jsonl + runner**(runner 结构抄 `evals/run_ch06_eval.py`:argparse/契约校验/SKIP/汇总打印)。
- [ ] **Step 2: 数据契约自检**:`uv run python evals/run_ch07_eval.py --summary-only` → SKIP 退出 0;故意删一条 expect → 退出 2。
- [ ] **Step 3: 真模型首跑**(Task 10 后即可跑):记录 PASS 率到任务报告;PASS<100% 时调提示词(PROMPTS 只动 SUMMARY_SYSTEM_PROMPT,不动校验),复跑至 8/8。
- [ ] **Step 4: Commit** `feat(ch07): 摘要提示词评估集与 runner`。

### Task 16: README、验收演练与全量绿

**Files:**
- Modify: `README.md`(ch07 段前插,沿用「chXX 段完整保留」惯例)、`dev-notes/ch07.md`(追记计划完成)

**Interfaces:**
- Produces(README ch07 段必含,命令可复制即跑):
  1. apply 两个 SQL 的新配置/新键说明;
  2. 启动命令(含 `LOG_FILE` 生效说明与 `tail -f log/app.log`);
  3. 验收 2 演示:`MODEL_CONTEXT_WINDOW=18000 MAX_OUTPUT_TOKENS=2000 MAX_USER_INPUT_TOKENS=2000 MAX_AGENT_STEPS=3 TOOL_RESULT_MAX_TOKENS=1200 RERANK_TOP_K=5` 环境变量下起服务 + 20 轮脚本化对话(curl 序列),grep `层1 降级`/`summary trigger 层2 约`/`summary done 第1段`;末轮问「最开始那个订单后来怎么说」并断言回答含订单号;
  4. 验收 3:默认配置 20 轮,`grep -c "层1 降级\|summary trigger" log/app.log` 为 0;
  5. 预算不足报警演示:仅 `MODEL_CONTEXT_WINDOW=6000` 起服 → 启动日志见 `上下文预算不足`;
  6. 测试与评估命令(`pytest -q` / `run_ch07_eval.py`)、侧栏操作说明。

- [ ] **Step 1: 写 README 段**。
- [ ] **Step 2: 验收演练**(真模型,MySQL/Milvus 在跑):按 2/3/5 逐条实测,命令输出与 grep 结果原文追记 `dev-notes/ch07.md`;不达标回到对应任务修,不许在 README 里写没跑过的命令。
- [ ] **Step 3: 全量**:`NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run pytest -q` 绿 + 评估 8/8。
- [ ] **Step 4: Commit** `docs(ch07): README 验收文档与演练留痕`。

---

## 任务依赖备注

- 1→2→3 串行(配置/口径是地基);4 独立可并行于 2/3;5/6 依赖 2/4;7 依赖 2/4;8 依赖 3–7;9/10/11 依赖 8;12 依赖 8(10 完成 11 后全仓绿);13 依赖 1/4;14 依赖 13;15 依赖 7(真模型首跑在 10 后);16 收尾。
- Task 8 起允许既有测试暂时红(接口面切换期),Task 10 Step 4 起全仓必须绿——中间态不 commit 到 main 之外的分支也照常逐任务 commit。
