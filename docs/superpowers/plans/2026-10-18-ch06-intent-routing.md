# ch06 分流器正式版实施计划(意图识别 / 指代消解 / Query 扩写 / 售后确定性子流程)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 ch05 的占位分流器升级为正式版:LLM 指代消解 + 八类意图(含「其他」)+ 核心售后场景 Query 扩写 + 退款/售后确定性子流程(订单槽位、订单卡片 HITL、政策检索、可退判断、退款表单)。

**Architecture:** 在 ch05 主图内联扩展(方案 A):`resolve_ctx` 接 LLM 改写、`classify_intent` 出八类 + confidence、新增 `after_sales_slot → fetch_order/pick_order → after_sales_retrieve → confidence_gate → agent` 确定性子路径;缺订单号用 LangGraph `interrupt()` 暂停,服务层把 `updates` 流的 `__interrupt__` 翻译成 SSE `order_options`,前端点选后以 `Command(resume=...)` 续跑同一轮。

**Tech Stack:** LangGraph 1.2.11(`interrupt`/`Command`/`stream_mode=["custom","updates"]`)、langchain-core 1.6、FastAPI 0.141、SQLAlchemy 2、原生 HTML/JS。

**Spec:** `docs/superpowers/specs/2026-10-18-ch06-intent-routing-design.md`(执行者两者都读)

## Global Constraints

- 分支 `ch06-intent-routing`;Windows Git Bash;跑真模型/服务加 `NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8` 前缀
- 意图八类字面量:`商品咨询/退款退货/物流/订单/售后/投诉/闲聊/其他`;路由:商品咨询·其他→knowledge,退款退货·售后→after_sales,物流·订单→business,投诉→complaint,闲聊→chitchat
- 兜底口径:解析失败/LLM 异常 → `其他` + `confidence=0.0`(取代 ch05 的「商品咨询」兜底)
- 新配置:`intent_small_model=""`、`intent_escalation_threshold=0.6`、`after_sales_max_queries=4`、`preprocess_timeout_seconds=15.0`
- `VALID_ACTIONS = ("human", "ticket", "refund")`;售后路由只绑 `suggest_actions`
- `order_options` 事件只能由服务层从 `__interrupt__` 翻译;`after_sales_pick_order` 在 `interrupt()` 前不得 writer/返回消息
- 退款单:`tickets` 表、`ticket_type="售后"`、description `退款申请|订单:<id>|原因:<reason>`、**不改**会话状态
- 固定订单:1001/1002/1003;未知单号返回 `{"error":"order_not_found"}`;mock 工具延迟测试置 (0,0)
- 不新增 DB 表;不新增业务工具(唯一控制工具扩展是 `suggest_actions` 的 refund 动作)
- 涉及 LangGraph API 拿不准先查 Context7(`/langchain-ai/langgraph`);前端只改 `app/static/index.html`

## Review Focus

1. **中断重复事件**:恢复时节点重跑,若 `after_sales_pick_order` 在 interrupt 前发卡片事件 → 用户看到两张卡;测试必须钉「节点零 writer 输出」
2. **resume 失效**:进程重启/中断被消费后 resume → 必须 409,不得静默新建轮或 500
3. **暂停轮落库**:暂停轮 `log_turn` 未执行,服务层 finally 不得把 `[Human, ""]` 误落库;恢复后只落一轮完整消息
4. **暂停中发新消息**:必须丢弃待定 thread(删 checkpointer)后按新轮处理,否则新消息被塞进暂停状态、图一直停着
5. **多路检索合并**:同一 chunk 命中多条查询时按 chunk_id 去重取最高分,`n` 连续、interleave 后前端角标不串
6. **refund 动作边界**:模型只应在可退且用户要申请时给 refund;非法/越界 action 仍被 `VALID_ACTIONS` 过滤;refund 事件必须带 order_id
7. **意图兜底**:LLM 返回非 JSON/超类目/超时 → 其他,绝不 500、不中断;小模型低置信必须真的升级大模型(测试钉小模型被调、大模型被调)

---

### Task 1: 分支、留痕与评估集基线

**Files:**
- Create: `evals/ch06_intent_cases.jsonl`、`evals/ch06_expand_cases.jsonl`、`evals/run_ch06_eval.py`
- Modify: `dev-notes/ch06.md`(追加本阶段)

**Interfaces:**
- Produces: 评估集 JSONL 字段契约——intent cases:`{"case_id","turns":[{"user","expect_intent","expect_resolved_contains"?}]}`;expand cases:`{"case_id","user","order_summary","min_queries","expect_any":[...]}`;runner CLI `uv run python evals/run_ch06_eval.py [--intent-only|--expand-only]`

- [ ] **Step 1: 写评估集**

`evals/ch06_intent_cases.jsonl` ≥12 组,覆盖:物流→「它能退吗」→物流、商品咨询→「这个多少钱」、售后→「保修多久」、投诉、闲聊、怪问题(「帮我写首诗」「今天股市怎么样」)分别落其他;每轮标 `expect_intent` 与 `expect_resolved_contains`(仅指代轮需要)。

`evals/ch06_expand_cases.jsonl` ≥8 条,覆盖:破损退款、七天无理由、换货运费、少发漏发、质量问题维修;每条标 `min_queries` 与 `expect_any`(至少一条查询含关键词)。

- [ ] **Step 2: 写 runner**

`evals/run_ch06_eval.py`:读两份 JSONL,用 `get_chat_model(settings, temperature=0)` 直接调 `make_resolve_ctx`/`make_classify_intent`/`expand_query`(不建图、不连库);逐轮打印 PASS/FAIL、意图准确率、JSON 解析成功率、扩写条数;退出码 0/1。**基线预期红**(实现尚未存在,import 会失败)——先让脚本能跑并打印 `SKIP: 模块未实现`,记录基线到 dev-notes。

- [ ] **Step 3: 跑基线并留痕**

Run: `NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python evals/run_ch06_eval.py`
Expected: 打印 `SKIP: app.graph.nodes.preprocess.make_resolve_ctx 未实现` 并退出 0(基线占位)

- [ ] **Step 4: Commit**

```bash
git add evals/ch06_intent_cases.jsonl evals/ch06_expand_cases.jsonl evals/run_ch06_eval.py dev-notes/ch06.md docs/superpowers/specs/2026-10-18-ch06-intent-routing-design.md
git commit -m "docs(ch06): spec + 评估集 + 基线 runner + brainstorm 留痕"
```

---

### Task 2: State / 路由表 / prompts / 配置骨架

**Files:**
- Modify: `app/graph/state.py`、`app/graph/prompts.py`、`app/core/config.py`、`.env.example`
- Test: `tests/test_graph_state.py`、`tests/test_config.py`

**Interfaces:**
- Produces:
  - `INTENTS` 八类;`INTENT_ROUTES`/`ROUTE_NODES` 新表;`VALID_ACTIONS=("human","ticket","refund")`
  - `ChatGraphState` 新键(7 个):`intent_confidence: float|None`、`after_sales_scope: str|None`、`order_id: str|None`、`order_data: dict|None`、`order_lookup_ok: bool|None`、`expanded_queries: list[str]`、`after_sales_cancelled: bool|None`
  - 状态键集合断言扩到 20;服务层每轮 input 必须显式给全 20 键(Task 11 同步)
  - `Toolkit.after_sales_retrieve: BaseTool|None = None`、`Toolkit.order_options: list[dict]|None = None`(尾部追加)
  - prompt 常量:`RESOLVE_SYSTEM_PROMPT`、`INTENT_SYSTEM_PROMPT`(八类 + confidence + few-shot)、`QUERY_EXPAND_SYSTEM_PROMPT`、`AGENT_AFTER_SALES_SYSTEM_PROMPT`、`AFTER_SALES_CANCEL_REPLY`、`ORDER_NOT_FOUND_REPLY`
  - Settings:`intent_small_model: str = ""`、`intent_escalation_threshold: float = 0.6`、`after_sales_max_queries: int = 4`、`preprocess_timeout_seconds: float = 15.0`

- [ ] **Step 1: 改失败测试**

`tests/test_graph_state.py`:八类断言、`VALID_ACTIONS` 含 refund、state 键集合扩到 20、`Toolkit()` 新字段默认 None、prompt 枚举覆盖八类且含 `confidence`/`其他`。`tests/test_config.py`:四个新字段缺省值。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_graph_state.py tests/test_config.py -q`
Expected: FAIL(KeyError/AttributeError/断言不符)

- [ ] **Step 3: 实现常量与配置**

按 Interfaces 写 `state.py`/`prompts.py`/`config.py`/`.env.example`。意图 prompt 必须含八类名称、`{"intent","confidence"}` JSON 契约与至少四条边界 few-shot;售后 prompt 必须含 `suggest_actions`、`refund`、「【无法回答】」与「不得编造订单数据」。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_graph_state.py tests/test_config.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/graph/state.py app/graph/prompts.py app/core/config.py .env.example tests/test_graph_state.py tests/test_config.py
git commit -m "feat(ch06): 八类意图/新状态键/售后 prompt/配置骨架"
```

---

### Task 3: 指代消解节点

**Files:**
- Modify: `app/graph/nodes/preprocess.py`
- Test: `tests/test_graph_preprocess.py`

**Interfaces:**
- Produces: `make_resolve_ctx(llm: BaseChatModel, *, timeout: float) -> node`;缺省 `resolve_ctx` 保留原样透传(无 LLM/单测形态)。节点返回 `{"resolved_question": str, "turn_messages": [HumanMessage(user_message)]}`
- 行为:LLM 失败/超时/坏 JSON/空字段 → `resolved_question = user_message`;成功 → 用 `resolved_question`;日志 `[node:resolve_ctx] raw=... resolved=...`

- [ ] **Step 1: 写失败测试**

在 `tests/test_graph_preprocess.py` 增加:
```python
async def test_resolve_ctx_uses_llm_rewrite():
    fake = RunnableLambda(lambda _: '{"resolved_question": "订单 1001 的耳机能退吗"}')
    out = await make_resolve_ctx(fake, timeout=1.0)({"user_message": "它能退吗", "messages": [HumanMessage("订单 1001 买的耳机")]})
    assert out["resolved_question"] == "订单 1001 的耳机能退吗"
    assert out["turn_messages"] == [HumanMessage("它能退吗")]

async def test_resolve_ctx_passthrough_when_complete():
    fake = RunnableLambda(lambda _: '{"resolved_question": "退货政策是什么"}')
    out = await make_resolve_ctx(fake, timeout=1.0)({"user_message": "退货政策是什么", "messages": []})
    assert out["resolved_question"] == "退货政策是什么"

async def test_resolve_ctx_falls_back_on_garbage_and_error():
    for fake in (RunnableLambda(lambda _: "没有 JSON"), RunnableLambda(lambda _: '{"resolved_question": ""}')):
        out = await make_resolve_ctx(fake, timeout=1.0)({"user_message": "它能退吗", "messages": []})
        assert out["resolved_question"] == "它能退吗"
    async def boom(_): raise RuntimeError("down")
    out = await make_resolve_ctx(RunnableLambda(boom), timeout=1.0)({"user_message": "它能退吗", "messages": []})
    assert out["resolved_question"] == "它能退吗"

async def test_resolve_ctx_times_out_fast():
    async def slow(_):
        await asyncio.sleep(0.5)
        return '{"resolved_question": "x"}'
    started = time.monotonic()
    out = await make_resolve_ctx(RunnableLambda(slow), timeout=0.05)({"user_message": "原话", "messages": []})
    assert out["resolved_question"] == "原话"
    assert time.monotonic() - started < 0.3
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_graph_preprocess.py -q`
Expected: FAIL(`make_resolve_ctx` 未定义)

- [ ] **Step 3: 实现**

`make_resolve_ctx` 工厂:构 prompt(系统 + 最近 6 条历史文本 + 本轮原话),`asyncio.wait_for(llm.ainvoke(...), timeout)`,复用 `_first_json_block` 解析 `resolved_question`;非空字符串才采用。`resolve_ctx` 原样保留。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_graph_preprocess.py -q` → PASS

- [ ] **Step 5: Commit**

```bash
git add app/graph/nodes/preprocess.py tests/test_graph_preprocess.py
git commit -m "feat(ch06): 指代消解节点(LLM+历史,失败透传)"
```

---

### Task 4: 意图识别节点(八类 + confidence + 小模型升级)

**Files:**
- Modify: `app/graph/nodes/preprocess.py`
- Test: `tests/test_graph_preprocess.py`

**Interfaces:**
- Produces: `make_classify_intent(llm, *, small_llm: BaseChatModel|None = None, escalation_threshold: float = 0.6, timeout: float) -> node`;返回 `{"intent","route","intent_confidence"}`;解析失败 → `其他` + 0.0;小模型 `confidence < threshold` 或异常 → 大模型重判
- 日志:`[node:classify_intent] intent=... confidence=... route=... escalated=...`

- [ ] **Step 1: 写失败测试**

```python
async def test_classify_eight_classes_and_confidence():
    fake = RunnableLambda(lambda _: '{"intent": "售后", "confidence": 0.82}')
    out = await make_classify_intent(fake, timeout=1.0)({"user_message": "耳机坏了", "messages": []})
    assert out == {"intent": "售后", "route": "after_sales", "intent_confidence": 0.82}

async def test_classify_weird_question_goes_other():
    fake = RunnableLambda(lambda _: '{"intent": "其他", "confidence": 0.9}')
    out = await make_classify_intent(fake, timeout=1.0)({"user_message": "帮我写首诗", "messages": []})
    assert out["intent"] == "其他" and out["route"] == "knowledge"

async def test_classify_falls_back_to_other_on_garbage():
    for fake in (RunnableLambda(lambda _: "不是 JSON"), RunnableLambda(lambda _: '{"intent": "外星"}'),
                 RunnableLambda(lambda _: '{"intent": "闲聊"}')):
        out = await make_classify_intent(fake, timeout=1.0)({"user_message": "x", "messages": []})
        assert out["intent"] == "其他" and out["intent_confidence"] == 0.0
    # 第三例:缺 confidence 键 → 其他(强制 JSON 契约)

async def test_classify_escalates_when_small_confident_low():
    small = RunnableLambda(lambda _: '{"intent": "商品咨询", "confidence": 0.3}')
    big = RunnableLambda(lambda _: '{"intent": "售后", "confidence": 0.9}')
    out = await make_classify_intent(big, small_llm=small, escalation_threshold=0.6, timeout=1.0)(
        {"user_message": "耳机坏了", "messages": []})
    assert out["intent"] == "售后"

async def test_classify_uses_small_when_confident():
    small = RunnableLambda(lambda _: '{"intent": "物流", "confidence": 0.9}')
    async def boom(_): raise AssertionError("大模型不应被调")
    out = await make_classify_intent(RunnableLambda(boom), small_llm=small, escalation_threshold=0.6, timeout=1.0)(
        {"user_message": "到哪了", "messages": []})
    assert out["intent"] == "物流"

async def test_classify_small_error_escalates():
    async def small_boom(_): raise RuntimeError("small down")
    big = RunnableLambda(lambda _: '{"intent": "订单", "confidence": 0.8}')
    out = await make_classify_intent(big, small_llm=RunnableLambda(small_boom), timeout=1.0)(
        {"user_message": "订单 1001", "messages": []})
    assert out["intent"] == "订单"
```

- [ ] **Step 2: 跑测试确认失败** → FAIL(签名不接受新参/无 confidence)

- [ ] **Step 3: 实现**

`make_classify_intent` 重写:构 prompt;小模型存在时先调,`_parse_intent` 返回 `(intent, confidence)`;confidence 缺省/非法 → 视为 0.0 触发升级;大模型结果解析;最终兜底 `("其他", 0.0)`。`route = INTENT_ROUTES[intent]`。

- [ ] **Step 4: 跑测试确认通过** → PASS(同时跑全量 preprocess)

- [ ] **Step 5: Commit**

```bash
git add app/graph/nodes/preprocess.py tests/test_graph_preprocess.py
git commit -m "feat(ch06): 八类意图识别 + confidence + 小模型低置信升级"
```

---

### Task 5: Query 扩写模块

**Files:**
- Create: `app/knowledge/query_expand.py`
- Test: `tests/test_query_expand.py`

**Interfaces:**
- Produces: `async def expand_query(llm, question: str, order_summary: str = "", max_queries: int = 4) -> list[str]`
- 行为:成功 → 非空字符串、原序去重、≤max_queries;失败/空 → `[question]`;不抛异常

- [ ] **Step 1: 写失败测试**

覆盖:正常 JSON、代码围栏/散文前缀、字符串非数组降级、空数组降级、去重、超上限截断、LLM 异常降级、条目非字符串剔除。断言失败时返回 `[question]` 逐字。

- [ ] **Step 2: 跑测试确认失败** → FAIL(模块不存在)

- [ ] **Step 3: 实现**

复用 `rewrite_query` 的 `parse_json_object`;prompt 用 `QUERY_EXPAND_SYSTEM_PROMPT`;全部异常吞掉返回 `[question]`。

- [ ] **Step 4: 跑测试确认通过** → PASS

- [ ] **Step 5: Commit**

```bash
git add app/knowledge/query_expand.py tests/test_query_expand.py
git commit -m "feat(ch06): Query 扩写模块(强制 JSON queries,容错降级)"
```

---

### Task 6: 多查询检索工具与 retriever 抽取

**Files:**
- Modify: `app/knowledge/retriever.py`、`app/tools/knowledge.py`
- Create: `app/tools/after_sales.py`
- Test: `tests/test_retriever.py`、`tests/test_tools_after_sales.py`

**Interfaces:**
- `retriever.rerank_candidates(*, store, reranker, ranked_queries: list[str], query_vectors: list[list[float]], top_k: int, texts_by_id: dict[int,str], category: str|None=None, candidates: int=50) -> list[tuple[int,float]]`——每查询独立 hybrid+rerank,按 chunk_id 去重取最高分,降序截 top_k
- `make_after_sales_retrieve(session_factory, settings, *, embedder=None, store=None, reranker=None, low_conf_sink=None, conversation_id=None, user_message=None)` → BaseTool `after_sales_retrieve(queries: list[str]) -> str`,出参同 `query_faq`(`{"results":[{"n",...}]}` 或 `{"results":[],"hint":...}`),零召回/低分落池语义同 ch04
- `query_faq` 内部改调 `rerank_candidates`(单查询路径),行为不变

- [ ] **Step 1: 写失败测试**

`tests/test_tools_after_sales.py`:两查询命中同一 chunk 去重取高分、`n` 从 1 连续、interleave 同 ch04、零召回落池、top1 低分落池 hint 同 `_HINT_GATE`、无 sink 不炸、空 queries 返回 `_HINT_MISS` 不落池。
`tests/test_retriever.py`:补 `rerank_candidates` 单/多查询等价与去重断言(原有用例全部保持)。

- [ ] **Step 2: 跑测试确认失败** → FAIL(模块/函数不存在)

- [ ] **Step 3: 实现**

先抽 `rerank_candidates` 并让 `retrieve_with_rerank` 委托它(单查询 = `[query_text]`),保证 ch04 测试不改即绿;再实现 `make_after_sales_retrieve`,在工具内用 `embed_query` 逐条编码、调用 `rerank_candidates`,闸与出参复用 `query_faq` 同款逻辑(可抽 `_format_results` 到 `app/tools/knowledge.py` 供两工具共用)。

- [ ] **Step 4: 跑测试确认通过** → `pytest tests/test_retriever.py tests/test_tools_knowledge.py tests/test_tools_after_sales.py -q` 全绿

- [ ] **Step 5: Commit**

```bash
git add app/knowledge/retriever.py app/tools/knowledge.py app/tools/after_sales.py tests/test_retriever.py tests/test_tools_after_sales.py
git commit -m "feat(ch06): 多查询检索工具(去重合并)+ retriever 复用抽取"
```

---

### Task 7: 固定 mock 订单源

**Files:**
- Modify: `app/tools/mock_data.py`、`app/tools/ecommerce.py`
- Test: `tests/test_tools_mock.py`

**Interfaces:**
- `mock_data.FIXED_ORDERS: dict[str, dict]`——1001/1002/1003,字段 `order_id/status/amount/items/created_at/signed_at`
- `mock_data.list_orders() -> list[dict]`(卡片字段:`order_id/title/status/amount/signed_at`)
- `mock_data.random_order(order_id)` → 命中返回固定订单,未知返回 `{"error":"order_not_found","order_id":...}`
- `mock_data.random_logistics(order_id)` → 命中按订单状态生成轨迹,未知同上
- `query_product` 保持随机

- [ ] **Step 1: 写失败测试**

断言:1001/1002/1003 各字段稳定;`list_orders()` 恰三条且含卡片五字段;未知单号返回 `order_not_found`;`query_order("1001")` 连续两次结果相同。

- [ ] **Step 2: 跑测试确认失败** → FAIL

- [ ] **Step 3: 实现** 固定订单表(含签收日期,便于 Agent 判断 7 天);`random_product` 不变。

- [ ] **Step 4: 跑测试确认通过** → PASS

- [ ] **Step 5: Commit**

```bash
git add app/tools/mock_data.py app/tools/ecommerce.py tests/test_tools_mock.py
git commit -m "feat(ch06): 固定 mock 订单源(1001/1002/1003)与订单卡片字段"
```

---

### Task 8: 售后子流程节点

**Files:**
- Create: `app/graph/nodes/after_sales.py`
- Test: `tests/test_graph_after_sales.py`

**Interfaces:**
- `after_sales_slot(state) -> dict`:`{"after_sales_scope": "order"|"policy", "order_id": str|None}`
  - 规则:原话/消解问法含订单号(4-20 位数字) → order + 该号;含指代词(这个/这单/它/该订单)+ 问法含退货退款类词 → order,订单号取历史最近出现的订单号;否则 policy
- `route_after_slot(state) -> str`:`order` 且有 order_id → `after_sales_fetch_order`;`order` 无单号 → `after_sales_pick_order`;否则 `retrieve_knowledge`
- `make_after_sales_fetch_order(tools: list[BaseTool]) -> node`:调 `query_order`(ToolRegistry 同款超时/异常兜底),返回 `{"order_data","order_lookup_ok"}`;失败/未找到 → `order_lookup_ok=False`,不抛
- `after_sales_pick_order(state) -> dict`:调用 `interrupt({"type":"order_options","items": [...]})`;resume 值 `{"order_id":...}` → `{"order_id":..., "order_lookup_ok": None}`;`{"cancelled": true}` → `{"after_sales_cancelled": True}`(`after_sales_cancelled` 已在 Task 2 的 state 中定义)
- `route_after_pick(state) -> str`:cancelled → `after_sales_cancel_reply`,否则 → `after_sales_fetch_order`
- `after_sales_cancel_reply(state) -> dict`:发 `reply(kind=after_sales_cancelled)` 固定话术(`AFTER_SALES_CANCEL_REPLY`),返回消息

- [ ] **Step 1: 写失败测试**

覆盖:槽位四类(有单号/指代+历史单号/纯政策/指代无历史单号);fetch 成功/未知单号/工具抛错;pick 节点 `interrupt` 收到 resume 值后续跑、取消分支、**节点在 interrupt 前 writer 零输出**(用 fake interrupt 喂值,断言 `writer == []`);路由函数两向。

- [ ] **Step 2: 跑测试确认失败** → FAIL(模块不存在)

- [ ] **Step 3: 实现**

`after_sales_slot` 纯函数;`fetch_order` 走 `ToolRegistry`(settings 注入超时/重试);`pick_order` 用 `langgraph.types.interrupt`,items 从 `config["configurable"]["toolkit"].order_options` 取(无则空列表)。

- [ ] **Step 4: 跑测试确认通过** → PASS

- [ ] **Step 5: Commit**

```bash
git add app/graph/nodes/after_sales.py tests/test_graph_after_sales.py app/graph/state.py
git commit -m "feat(ch06): 售后子流程节点(槽位/取单/订单卡片 interrupt/取消)"
```

---

### Task 9: 售后 Agent 与工具面扩展

**Files:**
- Modify: `app/graph/nodes/agent.py`
- Test: `tests/test_graph_agent.py`

**Interfaces:**
- `_system_prompt` 增售后分支:`route == "after_sales"` → `AGENT_AFTER_SALES_SYSTEM_PROMPT` + 订单数据块 + 证据块;订单缺失追加「订单未查到」提示
- 工具面:`route == "after_sales"` 只绑 `suggest_actions`(超限同样)
- `tools` 节点:`actions` 事件在含 `refund` 时附 `order_id=state.get("order_id")`
- `_legal_actions` 自动接受 refund(Task 2 的 VALID_ACTIONS)

- [ ] **Step 1: 写失败测试**

售后 system 含订单号/签收日期/prompt 前缀;售后 binds 恰 `["suggest_actions"]`;refund actions 事件带 order_id;human/ticket 事件不带该键;原有知识/业务路断言保持。

- [ ] **Step 2: 跑测试确认失败** → FAIL

- [ ] **Step 3: 实现** 按 Interfaces;订单块渲染 `订单号/状态/商品(qty×title)/金额/签收日期`。

- [ ] **Step 4: 跑测试确认通过** → PASS

- [ ] **Step 5: Commit**

```bash
git add app/graph/nodes/agent.py tests/test_graph_agent.py
git commit -m "feat(ch06): 售后 Agent prompt/工具面与 refund 动作事件"
```

---

### Task 10: 图组装

**Files:**
- Modify: `app/graph/builder.py`
- Test: `tests/test_graph_builder.py`

**Interfaces:**
- `build_graph(*, llm, settings, store, checkpointer=None, intent_llm=None, resolve_llm=None, intent_small_llm=None, expand_llm=None)`
- 节点/边:见 spec §3;`resolve_llm is None` → 透传 `resolve_ctx`;`expand_llm is None` → 售后检索节点用 `query_faq` 单路(不扩写)
- `after_sales_retrieve` 节点逻辑(放 `after_sales.py`):有 `order_id`/`order_data` 且 `toolkit.after_sales_retrieve` 存在 → 先 `expand_query`(expand_llm 注入)再调工具;否则回落 `query_faq(resolved_question)`;出证据/`sources`/`evidence_pooled`,超时降级同 ch05

- [ ] **Step 1: 写失败测试**

`test_graph_builder.py` 补:①纯政策(「退货政策是什么」)→ 不弹卡片、走 sources;②订单相关有单号(「订单 1001 能退吗」)→ query_order 被调、after_sales_retrieve 被调、suggest_actions 绑面;③订单相关无单号 → 图首次运行停在 `__interrupt__`,resume 后续跑(用 `astream(stream_mode=["custom","updates"])` 断言 interrupt 与后续 reply);④取消 → 固定话术;⑤怪问题 → 其他 → 知识路;⑥`resolve_llm` 注入后 resolve 生效(最终检索 keyword 含补全实体)。

- [ ] **Step 2: 跑测试确认失败** → FAIL

- [ ] **Step 3: 实现** 组装新节点、三条条件边(`route_after_slot`/`route_after_pick`/`confidence_gate` 复用)、取消出口连 `log_turn`。

- [ ] **Step 4: 跑测试确认通过** → `pytest tests/test_graph_builder.py tests/test_graph_service.py -q`(服务层旧用例此时可能红,Task 11 修复)

- [ ] **Step 5: Commit**

```bash
git add app/graph/builder.py app/graph/nodes/after_sales.py tests/test_graph_builder.py
git commit -m "feat(ch06): 图组装——售后子流程内联与两分支拓扑"
```

---

### Task 11: 服务层 SSE / HITL / resume

**Files:**
- Modify: `app/services/graph_service.py`
- Test: `tests/test_graph_service.py`

**Interfaces:**
- `stream_reply(conversation_id, message)`:
  - 若存在待定中断(该 thread `snapshot.interrupts` 非空)→ `await self.graph.checkpointer.adelete_thread(conversation_id)` 后按新轮处理(丢弃待定);日志 `[service] pending interrupt discarded`
  - `astream(..., stream_mode=["custom","updates"])`:custom 直发;updates 含 `__interrupt__` → 发 `{"type":"order_options","conversation_id":...,"items":value["items"]}` 并置 `paused=True`
  - 暂停轮:不落部分保存,正常 yield `done`(由路由层发)
- `stream_resume(conversation_id, payload: dict)`:
  - `snapshot.interrupts` 为空 → raise `NoPendingInterruptError`;否则 `astream(Command(resume=payload), ...)`
  - custom/updates 处理同上;恢复后 `log_turn` 落本轮消息
- 导出 `NoPendingInterruptError(Exception)`

- [ ] **Step 1: 写失败测试**

覆盖:①事件桥仍逐字透传(intent 卡用 fake 八类 JSON);②订单卡片轮:事件序列 `order_options`、`snapshot.next` 非空、store 无新增消息;③resume:续跑出 reply/delta,store 恰一轮 `[Human, AI]`;④resume 无中断 → `NoPendingInterruptError`;⑤暂停中发新消息 → 旧 thread 状态被清、新消息正常处理(store 只有新轮一问一答);⑥取消 resume → 取消话术落库。

- [ ] **Step 2: 跑测试确认失败** → FAIL

- [ ] **Step 3: 实现** 按 Interfaces;保留最终 `stream_completed` 部分保存逻辑,暂停轮用 `paused` 标志跳过部分保存。

- [ ] **Step 4: 跑测试确认通过** → PASS

- [ ] **Step 5: Commit**

```bash
git add app/services/graph_service.py tests/test_graph_service.py
git commit -m "feat(ch06): 服务层 HITL——中断翻译/stream_resume/待定丢弃"
```

---

### Task 12: API 层(/api/chat resume + /api/refunds)

**Files:**
- Modify: `app/api/routes_chat.py`、`app/main.py`
- Create: `app/api/routes_refunds.py`
- Test: `tests/test_chat_api.py`、`tests/test_refunds_api.py`

**Interfaces:**
- `ChatRequest.resume: dict | None`;resume 分支调 `stream_resume`;`NoPendingInterruptError` → 409 `{"detail":"订单选择已失效,请重新提问"}`
- `create_refunds_router(session_factory) -> APIRouter`:`GET /api/refunds/reasons`、`POST /api/refunds`(校验 conversation_id 数字串/reason 在常量内;`TicketRepo.create`;不改会话状态);装配:`create_app` 生产形态挂载(refunds 只读 reasons 无 DB,但 POST 需 DB,按 tickets 同款条件挂)
- `main.create_app` 新注入参:`resolve_model`/`expand_model`/`intent_small_model`(None → 生产 temperature=0 实例;显式传 None 区分用哨兵?——用缺省参数 None 表示生产缺省,测试要禁用请传 `False` 哨兵,见 Step 3)

- [ ] **Step 1: 写失败测试**

`test_chat_api.py`:`resume` 正常续跑(order_options → resume → delta/done);无中断 resume → 409;暂停中不带 resume 新消息 → 200 且正常回答。`test_refunds_api.py`:reasons 列表恒定;reason 非法 400;conversation_id 非数字 400;真库通路径(integration,断言 tickets 行字段与会话状态仍「进行中」,跑后清理)。

- [ ] **Step 2: 跑测试确认失败** → FAIL

- [ ] **Step 3: 实现**

`resume` 分支在 `gen` 之前完成 first-event 语义(409 需在流开始前返回);main 注入:`resolve_model`/`expand_model`/`intent_small_model` 参数缺省 `None` → 生产构造低温实例,单测若不显式注入会真外呼——因此单测必须显式传 `False` 禁用(实现内部 `if param is False: None`)并在测试里使用;生产不传即构造。refunds description 拼装函数 `_refund_description(order_id, reason)` 导出供测试。

- [ ] **Step 4: 跑测试确认通过** → PASS

- [ ] **Step 5: Commit**

```bash
git add app/api/routes_chat.py app/api/routes_refunds.py app/main.py tests/test_chat_api.py tests/test_refunds_api.py
git commit -m "feat(ch06): /api/chat resume(409) + /api/refunds 端点"
```

---

### Task 13: 装配与 Toolkit

**Files:**
- Modify: `app/tools/__init__.py`、`app/main.py`
- Test: `tests/test_app_assembly.py`

**Interfaces:**
- `make_toolkit_builder(...)` 返回值额外含:`after_sales_retrieve=make_after_sales_retrieve(...)`、`order_options=mock_data.list_orders()`
- `create_app` 注入面新增 `resolve_model`/`expand_model`/`intent_small_model`(见 Task 12);生产把 `resolve_llm`/`expand_llm`/`intent_small_llm` 传给 `build_graph`
- InMemory 测试形态:默认空 Toolkit(`Toolkit([], None, None)`),不触网

- [ ] **Step 1: 写失败测试**

断言 builder 产出的 Toolkit 含 after_sales_retrieve 与非空 order_options;create_app 生产形态把三个模型参数透传进 build_graph(monkeypatch `app.main.build_graph` 捕获 kwargs);InMemory 形态不构造真实模型。

- [ ] **Step 2: 跑测试确认失败** → FAIL

- [ ] **Step 3: 实现** 按 Interfaces;`GraphChatService` 无需改调用形态(Toolkit 字段内部)。

- [ ] **Step 4: 跑测试确认通过** → PASS;顺手跑全量 `uv run pytest -q` 记录剩余红项(前端无关)

- [ ] **Step 5: Commit**

```bash
git add app/tools/__init__.py app/main.py tests/test_app_assembly.py
git commit -m "feat(ch06): Toolkit/装配——售后检索工具与订单卡片注入"
```

---

### Task 14: 前端订单卡片 + 退款表单(Vibe Coding)

**Files:**
- Modify: `app/static/index.html`

**Interfaces:**
- 消费新事件 `order_options`;`actions` 含 refund;`POST /api/refunds`、`GET /api/refunds/reasons`
- 样式类:`.order-list`、`.order-card`、`.order-card.picked`、`.refund-form`、`.refund-form select/input/button`

- [ ] **Step 1: 实现订单卡片**

`order_options` 帧 → 当前 `ai.box` 内 `.order-list`;卡片显示订单号/状态/标题/金额;点选 → 全组置灰、`addBubble("user","已选择订单 "+id)`、清空 `ai.raw/body`、`ai.paused=false`、以同一 `send` 的 SSE 解析逻辑 POST `{conversation_id, message:"已选择订单 "+id, resume:{order_id:id}}` 并把事件继续渲染进同一气泡。

- [ ] **Step 2: 实现暂停态收尾**

`order_options` 到达置 `ai.paused=true`;流关闭时 `if (ai.paused) { /* 不挂反馈 */ } else finishAiTurn(ai)`;暂停中发新消息时旧气泡卡片置灰并 `ai.paused=false`。

- [ ] **Step 3: 实现退款按钮与表单**

`actions` 含 refund → `mountRefund(ai, ev.order_id)`:按钮「申请退款」→ 展开表单(订单号只读、原因下拉 fetch reasons、提交);提交 `POST /api/refunds`,成功 `addSysNote("退款申请已提交:"+ticket_no, true)` 并锁定表单,失败提示重试。

- [ ] **Step 4: 浏览器手工验收(Vibe)**

启动服务,浏览器实测四条:①「我要退货」弹卡片;②点选 1001 后同一气泡继续出判定;③可退时「申请退款」展开表单;④提交后系统提示工单号;再测暂停中发新消息恢复正常。截图/文字记录到 dev-notes。

- [ ] **Step 5: Commit**

```bash
git add app/static/index.html
git commit -m "feat(ch06): 前端订单卡片/暂停续跑/退款表单(Vibe Coding)"
```

---

### Task 15: README 与验收文档

**Files:**
- Modify: `README.md`

**Interfaces:** 顶部标题改为 ch06;新增四条验收 curl(多轮意图/怪问题/「这个能退吗」/订单卡片 resume 与退款);SSE 帧一览补 `order_options` 与 refund 动作;测试与评估命令。

- [ ] **Step 1: 改 README** 按上述结构;命令全部可执行(先跑一遍再贴输出)。
- [ ] **Step 2: 实测四条验收** 起服务跑 curl,记录实际帧序与日志;结果写 dev-notes。
- [ ] **Step 3: Commit** `git commit -m "docs(ch06): README 验收与启动文档"`

---

### Task 16: 全量验证、code review 与 finish

**Files:** 无(流程任务)

- [ ] **Step 1: 全量测试** `NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run pytest -q`,目标:旧 385 + 新增全绿、零 skip(库起齐);失败先修。
- [ ] **Step 2: 评估集复跑** `uv run python evals/run_ch06_eval.py`,意图准确率与解析成功率记录;不达标回改 prompt 并复跑。
- [ ] **Step 3: 请求 code review**(`superpowers:requesting-code-review`):范围 = 后端+prompt;前端按用户要求排除。按反馈走修复波并记录。
- [ ] **Step 4: 留痕并收口** dev-notes 补 code review 结论与 finish 段;按用户口令执行 `superpowers:finishing-a-development-branch`。

---

## Self-Review(计划自审记录)

- Spec 覆盖:§3 拓扑→T10;§4 状态→T2/T8;§5 prompt→T3/T4/T5/T9;§6 SSE/API→T11/T12;§7 前端→T14;§8 模块→T2-T13;§9 错误→各任务测试;§10 测试评估→T1/T16;§11 验收→T15/T16。
- 类型一致:状态键名、Toolkit 字段、事件字段、函数签名在任务间逐字一致;`after_sales_cancelled` 在 T8 引入并同步 T2 的 state。
- Review Focus 七条均落到测试:T8(中断零事件)、T11/T12(409/丢弃待定/暂停不落库)、T6(去重)、T9(refund 边界)、T4(兜底/升级)。
- 比例:与 spec 规模相当,无整段实现代码。
