# ch05 LangGraph Workflow 编排 + ReAct 主力 Agent 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用 LangGraph StateGraph 替换 ChatService 手写编排:意图分流四出口(知识检索+置信度闸 / 直进 Agent / 投诉固定话术+建议 / 闲聊固定话术),图内手绘 ReAct 环,SSE 协议兼容扩展,前端「转人工」「建工单」双按钮。

**Architecture:** 图是唯一编排;节点经 `writer: StreamWriter` 参数发 SSE 事件(路由层只做桥);每轮 invoke 前 checkpointer 空则从 MySQL 回灌历史;log_turn 节点把本轮消息落 MySQL(事实源)。

**Tech Stack:** LangGraph 1.2.11(StateGraph/InMemorySaver/StreamWriter)、langchain 1.4、FastAPI、SQLAlchemy、原生 HTML/JS。

**Spec:** `docs/superpowers/specs/2026-10-09-ch05-langgraph-workflow-design.md`(本计划从 spec 论证,执行者两者都读)

## Global Constraints

- 分支 `ch05-langgraph-workflow`;Windows Git Bash 环境;跑真模型/服务命令加 `NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8` 前缀;测试 `uv run pytest`
- `pyproject` 显式加 `"langgraph>=1.2"`(Task 2;当前锁 1.2.11,不加新版本)
- 意图七类字面量:`物流/订单/商品咨询/退款退货/售后/投诉/闲聊`;映射(写死代码):商品咨询/退款退货→knowledge,物流/订单/售后→business,投诉→complaint,闲聊→chitchat
- `AGENT_MAX_STEPS=5`、`AGENT_MAX_TOKENS=20000`(Settings 字段 `agent_max_steps`/`agent_max_tokens`)
- 自评闸 marker 逐字 `【无法回答】`;检索闸阈值沿用 `settings.rerank_refusal_threshold`(在 query_faq 工具内,不重写)
- SSE 新事件形状:`{"type":"actions","options":["human","ticket"],"reason":str}`、`{"type":"reply","text":str,"kind":"chitchat"|"complaint"|"fallback"}`;既有事件(meta/delta/tool/sources/low_conf/error/done)语义不变
- 不新写业务工具;`create_ticket` 不进 agent 工具集;唯一新增工具 `suggest_actions`(控制类)
- 节点内不抛异常给编排:意图解析失败/LLM 失败兜底「商品咨询」;tools 执行走 `ToolRegistry`(永不抛契约);log_turn 落库失败只 warn
- 涉及 LangGraph API 用法拿不准时,先查 Context7 MCP(`/langchain-ai/langgraph` 或 `/websites/langchain_oss_python_langgraph`)再写

## Review Focus

1. **意图 LLM 返回非 JSON/超类目垃圾** → 必须静默兜底「商品咨询」走知识路,不得 500 不得中断(Task 3 测试钉)
2. **进程重启后首轮消息**(checkpointer 空 + MySQL 有历史)→ 上下文不丢,历史进 prompt(Task 8 测试钉)
3. **流中途中断**(上游炸/客户端断连)→ 已流出文本与用户消息落库,不丢已说话部分(Task 8 测试钉)
4. **actions 里混入非法值**(模型给 `["human","police"]`)→ 只保留合法子集,不炸不自动执行(Task 5 测试钉)
5. **限额临界**:agent 恰好达到步数/上限时不再绑工具、强制收敛出一句话,不无限环(Task 5 测试钉)

---

### Task 1: 分支 + 裸 Agent 循环热身脚本

**Files:**
- Create: `scripts/naive_agent_loop.py`

**Interfaces:**
- Consumes: `app.tools.ecommerce` 的 `query_order/query_product/query_logistics`(langchain `@tool` 对象,只当函数库用 `.ainvoke(args_dict)`);`app.core.config.get_settings()`
- Produces: 无(独立演示脚本,后续任务不引用)

- [ ] **Step 1: 建分支**

```bash
git checkout -b ch05-langgraph-workflow
```

- [ ] **Step 2: 写 `scripts/naive_agent_loop.py`**

要点(祛魅:暴露原始线格式,不包任何 agent 框架):
- httpx 直调 `{settings.llm_base_url}/chat/completions`,`tools` 是**手写的 JSON schema dict 列表**(把三个查询工具的 name/description/parameters 手敲成 dict——看见模型看到的东西)
- 主循环:`while True`:POST → `choice.message`;有 `tool_calls` → 逐个按 name 分发到 `TOOL_IMPL[name].ainvoke(args)`(结果作为 `{"role":"tool","tool_call_id":...}` 回灌),`continue`;没有 → `print(content)`,`break`
- `--max-steps`(缺省 8)防跑飞;超过即打印 `[已达步数上限]` 退出
- CLI:`python scripts/naive_agent_loop.py "订单 1001 到哪了" [--max-steps 8]`;读 `.env` 复用 `get_settings()`
- 每轮循环打印分隔线与「第 N 轮」,工具调用打印 `→ 调用 query_logistics({"order_id":"1001"})`

- [ ] **Step 3: 语法与导入验证**

Run: `uv run python -m py_compile scripts/naive_agent_loop.py && uv run python scripts/naive_agent_loop.py --help`
Expected: 无输出退出 0;--help 打印用法

- [ ] **Step 4: 真模型冒烟(留痕到 dev-notes 由协调者做,这里跑通即可)**

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python scripts/naive_agent_loop.py "订单 1001 到哪了"
```
Expected: ≥1 轮工具调用,最终打印含物流轨迹的中文回答

- [ ] **Step 5: Commit**

```bash
git add scripts/naive_agent_loop.py
git commit -m "feat(ch05): 祛魅热身——裸 Agent 循环脚本(原始线格式+手写工具schema)"
```

---

### Task 2: 图包骨架——State + Toolkit + prompts 常量 + langgraph 直依赖

**Files:**
- Create: `app/graph/__init__.py`(空)、`app/graph/state.py`、`app/graph/prompts.py`
- Modify: `pyproject.toml`(dependencies 加 `"langgraph>=1.2"`)
- Test: `tests/test_graph_state.py`

**Interfaces:**
- Produces(后续任务逐字引用):
  - `ChatGraphState(TypedDict)`:键 `messages: Annotated[list[BaseMessage], add_messages]`、`user_message: str`、`resolved_question: str`、`intent: str|None`、`route: str|None`、`evidence: list[dict]|None`、`evidence_ok: bool|None`、`reply_text: str|None`、`agent_steps: int`、`agent_tokens: int`、`suggested_actions: list[str]`、`turn_messages: Annotated[list[BaseMessage], add]`(`add` 即 `operator.add`)
  - `INTENTS: list[str]`(七类)、`INTENT_ROUTES: dict[str,str]`(七类→`knowledge/business/complaint/chitchat`)
  - `ROUTE_NODES: dict[str,str]`:`{"knowledge":"retrieve_knowledge","business":"agent","complaint":"complaint_reply","chitchat":"chitchat_reply"}`
  - `Toolkit`(dataclass):`business_tools: list`、`query_faq: BaseTool|None`、`low_conf_sink: LowConfSink|None`
  - 常量:`INTENT_SYSTEM_PROMPT`、`AGENT_KNOWLEDGE_SYSTEM_PROMPT`、`AGENT_BUSINESS_SYSTEM_PROMPT`、`CHITCHAT_REPLY`、`COMPLAINT_REPLY`、`FALLBACK_REPLY`、`VALID_ACTIONS = ("human", "ticket")`
  - `LowConfSink` Protocol 在 `app/graph/state.py` 原样新定义(签名同 `app/services/chat_service.py` 现版;旧文件 Task 9 才删,过渡期两处并存不互相 import)

- [ ] **Step 1: 写失败测试 `tests/test_graph_state.py`**

```python
def test_intent_routes_cover_all_seven():
    assert set(INTENT_ROUTES) == set(INTENTS)
    assert INTENT_ROUTES["商品咨询"] == "knowledge" and INTENT_ROUTES["退款退货"] == "knowledge"
    assert INTENT_ROUTES["物流"] == "business" and INTENT_ROUTES["订单"] == "business" and INTENT_ROUTES["售后"] == "business"
    assert INTENT_ROUTES["投诉"] == "complaint" and INTENT_ROUTES["闲聊"] == "chitchat"

def test_knowledge_prompt_keeps_marker_and_citation_rules():
    assert "【无法回答】" in AGENT_KNOWLEDGE_SYSTEM_PROMPT
    assert "[n]" in AGENT_KNOWLEDGE_SYSTEM_PROMPT
    assert "一般规则" not in AGENT_KNOWLEDGE_SYSTEM_PROMPT   # ch04 禁令不回潮

def test_agent_prompts_declare_suggest_actions_not_create_ticket():
    for p in (AGENT_KNOWLEDGE_SYSTEM_PROMPT, AGENT_BUSINESS_SYSTEM_PROMPT):
        assert "suggest_actions" in p and "create_ticket" not in p

def test_valid_actions_subset():
    assert set(VALID_ACTIONS) == {"human", "ticket"}
```

- [ ] **Step 2: 跑测试确认失败** — `uv run pytest tests/test_graph_state.py -q`,Expected: FAIL(`ModuleNotFoundError: app.graph`)

- [ ] **Step 3: 实现** — `pyproject` 加依赖后 `uv sync`;写 `state.py`(导入 `from langgraph.graph.message import add_messages`)与 `prompts.py`(两个 agent system prompt 从 `app/prompts/chat.py` 演化:知识路=证据限定+角标+marker+suggest_actions 规则;业务路=工具数据为准+suggest_actions 规则;两者都含「缺信息先追问用户」与「建议转人工/建工单时调 suggest_actions,不自行建单」;`CHITCHAT_REPLY` 一句轻松话术;`COMPLAINT_REPLY` 安抚+「可以为您转人工或建工单」;`FALLBACK_REPLY` 说明暂无依据、已记录反馈)

- [ ] **Step 4: 跑测试确认通过** — `uv run pytest tests/test_graph_state.py -q`,Expected: PASS

- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat(ch05): 图包骨架——ChatGraphState/Toolkit/意图路由表/prompts 常量"`

---

### Task 3: 预处理节点——resolve_ctx / classify_intent / route_by_intent

**Files:**
- Create: `app/graph/nodes/__init__.py`(空)、`app/graph/nodes/preprocess.py`
- Test: `tests/test_graph_preprocess.py`

**Interfaces:**
- Consumes: Task 2 的 `ChatGraphState/INTENT_ROUTES/INTENT_SYSTEM_PROMPT`
- Produces:
  - `async def resolve_ctx(state: ChatGraphState) -> dict` → `{"resolved_question": state["user_message"], "turn_messages": [HumanMessage(state["user_message"])]}`
  - `def make_classify_intent(llm: BaseChatModel) -> node`(闭包节点;入 prompt:系统提示 + 最近 4 条 `state["messages"]` 文本 + `user_message`;`llm.ainvoke`;容错解析首个 `{...}` JSON;非法/异常/超类目 → `"商品咨询"`;`logging.info` 意图)→ `{"intent": ..., "route": INTENT_ROUTES[intent]}`
  - `def route_by_intent(state: ChatGraphState) -> str` → `ROUTE_NODES[state.get("route") or "knowledge"]`

- [ ] **Step 1: 写失败测试**(fake LLM 用 `RunnableLambda` 返回固定 JSON 文本,先例:`make_query_faq` 测试的 rewriter 注入形态)

```python
async def test_classify_parses_intent_and_route():
    fake = RunnableLambda(lambda _: '{"intent": "投诉", "reason": "用户不满"}')
    node = make_classify_intent(fake)
    out = await node({"user_message": "我要投诉", "messages": []})
    assert out == {"intent": "投诉", "route": "complaint"}

async def test_classify_falls_back_on_garbage():
    fake = RunnableLambda(lambda _: '抱歉我不明白')       # 非 JSON
    out = await make_classify_intent(fake)({"user_message": "退款", "messages": []})
    assert out == {"intent": "商品咨询", "route": "knowledge"}

async def test_classify_falls_back_on_unknown_intent():
    fake = RunnableLambda(lambda _: '{"intent": "聊天天"}')  # 超出七类
    out = await make_classify_intent(fake)({"user_message": "嗨", "messages": []})
    assert out["intent"] == "商品咨询"

async def test_classify_falls_back_on_llm_error():
    async def boom(_): raise RuntimeError("upstream down")
    out = await make_classify_intent(RunnableLambda(boom))({"user_message": "查订单", "messages": []})
    assert out == {"intent": "商品咨询", "route": "knowledge"}   # 兜底不抛,走最安全的知识路

def test_route_by_intent_maps_to_nodes():
    assert route_by_intent({"route": "knowledge"}) == "retrieve_knowledge"
    assert route_by_intent({"route": "business"}) == "agent"
    assert route_by_intent({"route": "complaint"}) == "complaint_reply"
    assert route_by_intent({"route": "chitchat"}) == "chitchat_reply"
    assert route_by_intent({}) == "retrieve_knowledge"      # 缺路由兜底知识路
```

- [ ] **Step 2: 跑测试确认失败** — Expected: FAIL(模块不存在)
- [ ] **Step 3: 实现**(JSON 解析:正则取首个 `{...}` 平衡块或 `json.loads` 容错;`state.get("messages")[-4:]` 渲染为 `角色: 内容` 文本行拼进 prompt)
- [ ] **Step 4: 跑测试确认通过** — Expected: PASS
- [ ] **Step 5: Commit** — `git commit -am "feat(ch05): 预处理节点——指代消解透传+意图识别(容错兜底商品咨询)+路由表"`

---

### Task 4: 检索节点 + 置信度闸

**Files:**
- Create: `app/graph/nodes/retrieval.py`
- Test: `tests/test_graph_retrieval.py`

**Interfaces:**
- Consumes: Task 2 State;`config["configurable"]["toolkit"].query_faq`(ch04 `make_query_faq` 产物,本章程序化调用);`config["configurable"]["thread_id"]`
- Produces:
  - `async def retrieve_knowledge(state, config, writer) -> dict`:调 `query_faq.ainvoke({"keyword": state["resolved_question"], "category": ""})` → `json.loads`;有 `results` → `writer({"type":"sources","conversation_id":thread_id,"items":results})`;`logging.info("[node:retrieve_knowledge] ...")`;返回 `{"evidence": results}`(query_faq 为 None 或 JSON 坏 → `{"evidence": []}`)
  - `async def confidence_gate(state) -> dict` → `{"evidence_ok": bool(state["evidence"])}`(最简闸:非空即过;零召回/低分在 query_faq 内已落池,这里只看空不空)
  - `def gate_route(state) -> str` → `"agent"` 过 / `"fallback_reply"` 拦

- [ ] **Step 1: 写失败测试**(fake query_faq 用 `@tool` 包 `RunnableLambda` 语义的 async 函数;fake writer 用 `list.append` 收集)

```python
async def test_retrieve_emits_sources_and_evidence():
    fake = make_fake_query_faq(json.dumps({"results": [{"n": 1, "answer": "7 天无理由"}]}, ensure_ascii=False))
    writer = []
    out = await retrieve_knowledge({"resolved_question": "退货政策"}, _config(toolkit=Toolkit([], fake, None), cid="88"), writer)
    assert out == {"evidence": [{"n": 1, "answer": "7 天无理由"}]}
    assert writer == [{"type": "sources", "conversation_id": "88", "items": [...同证据...]}]

async def test_retrieve_bad_payload_yields_empty_evidence():
    fake = make_fake_query_faq('{"hint": "检索证据不足,请告知用户暂无法回答"}')   # 无 results 键
    out = await retrieve_knowledge({"resolved_question": "代写论文"}, _config(...), writer := [])
    assert out == {"evidence": []} and writer == []

async def test_retrieve_without_query_faq_degrades():
    out = await retrieve_knowledge({"resolved_question": "x"}, _config(toolkit=Toolkit([], None, None)), [])
    assert out == {"evidence": []}

async def test_gate_and_route():
    assert await confidence_gate({"evidence": [{}]}) == {"evidence_ok": True}
    assert await confidence_gate({"evidence": []}) == {"evidence_ok": False}
    assert gate_route({"evidence_ok": True}) == "agent"
    assert gate_route({"evidence_ok": False}) == "fallback_reply"
    assert gate_route({}) == "fallback_reply"
```

- [ ] **Step 2: 确认失败** → **Step 3: 实现** → **Step 4: 确认通过**
- [ ] **Step 5: Commit** — `git commit -am "feat(ch05): 检索节点复用 query_faq 本体 + 最简置信度闸"`

---

### Task 5: agent/tools 节点 + suggest_actions + ReAct 条件边(含 Settings 扩展)

**Files:**
- Create: `app/graph/nodes/agent.py`
- Modify: `app/core/config.py`(加 `agent_max_steps: int = 5`、`agent_max_tokens: int = 20000`)、`.env.example`(对应两行)
- Test: `tests/test_graph_agent.py`

**Interfaces:**
- Consumes: Task 2 prompts/Toolkit/`VALID_ACTIONS`;`app.services.trimmer.trim_history(messages, budget)`;`app.tools.registry.ToolRegistry(tools, timeout_seconds, max_retries, retry_delay_seconds)`;`tests.fakes.ScriptedChatModel`
- Produces:
  - `SUGGEST_ACTIONS_NAME = "suggest_actions"`;`@tool async def suggest_actions(options: list[str]) -> str`(`VALID_ACTIONS` 过滤后为空返回提示文本,非空返回「已记录建议」;工具本体无副作用)
  - `def make_agent_node(llm, settings) -> node`,`node(state, config, writer)`:
    - 超限判定:`state.get("agent_steps",0) >= settings.agent_max_steps or state.get("agent_tokens",0) >= settings.agent_max_tokens`
    - system prompt:route=="knowledge" 用知识路 prompt + 证据块(把 `state["evidence"]` 渲成 `[n] Q: ... A: ...` 列表拼进 system),否则业务路 prompt
    - 超限 → **不 bind_tools**(强制收敛);正常 → bind `toolkit.business_tools`
    - `msgs = [SystemMessage(sys)] + trim_history(list(state.get("messages", [])), settings.history_token_budget)`;`bound.astream(msgs, config)` 逐 chunk:text → `writer({"type":"delta","content":...})`;chunk 相加成 `AIMessageChunk`
    - token 累计:`acc.usage_metadata["total_tokens"]` 若在,否则 tiktoken 对 in/out 文本估算(沿用 cl100k 近似口径)
    - 收敛文本以 `【无法回答】` 开头且 `toolkit.low_conf_sink` 非 None → `await sink(user_message, "self_check", text[:200], thread_id, original_question=user_message)`
    - 返回 `{"messages": [final_ai], "turn_messages": [final_ai], "agent_steps": +1, "agent_tokens": +usage}`
  - `def make_tools_node(settings) -> node`:`state["messages"][-1].tool_calls` 逐个:`suggest_actions` → 参数过滤 `VALID_ACTIONS` 子集记入 `suggested_actions` + `writer({"type":"actions","options":合法子集,"reason":"agent"})` + 合成 ToolMessage(不执行);其余 → `ToolRegistry(toolkit.business_tools, settings.tool_timeout_seconds, settings.tool_max_retries, settings.tool_retry_delay_seconds).execute(tc)` + running/done 事件;返回 `{"messages": [tmsgs], "turn_messages": [tmsgs], "suggested_actions": ...}`
  - `def route_after_agent(state) -> str`:`state["messages"][-1].tool_calls` → `"tools"` 否则 `"log_turn"`

- [ ] **Step 1: 写失败测试**(ScriptedChatModel 序列驱动;fake toolkit 工具用 `@tool` 假件)

核心用例(命名即规格):
- `test_agent_streams_deltas_and_returns_final`:scripted 两段纯文本 → writer 收到 delta、state `agent_steps==1`、messages 增 1 条 AIMessage
- `test_agent_multi_step_loop`:scripted=[带 tool_calls 的 AIMessage, 纯文本 AIMessage] + 假 `query_order` → 第一轮 route `tools`、tools_node 执行回灌、第二轮 route `log_turn`;messages 里能看到 AIMessage(tool_calls)+ToolMessage+最终 AIMessage
- `test_agent_stops_binding_tools_at_step_limit`:settings 用 `agent_max_steps=1`,首步已耗 → `model.binds` 最后一次快照为空列表(不绑),输出无 tool_calls
- `test_agent_knowledge_path_injects_evidence_into_system`:scripted 模型 `seen` 快照里,首条 SystemMessage 含证据文本「7 天无理由」且含 `[1]`
- `test_agent_business_path_no_evidence_block`:业务路 seen 首条 System 不含证据渲染标记
- `test_agent_self_check_marker_sinks`:收敛文本以【无法回答】开头 + fake sink → sink 收到 `("...", "self_check", ..., "88")`
- `test_tools_node_suggest_actions_filters_illegal`:tool_calls 含 `suggest_actions(["human","police"])` → `suggested_actions==["human"]`、actions 事件 options==["human"]、无异常
- `test_tools_node_emits_running_done_events`:假工具 → writer 收 `{"type":"tool","name":...,"status":"running"}` 与 `done, ok:True`

- [ ] **Step 2: 确认失败** → **Step 3: 实现**(config.py 两字段+env.example 同步) → **Step 4: 确认通过**(本组全绿)
- [ ] **Step 5: `uv run pytest tests/ -q -m "not integration"` 全量单测零回归** — Expected: 全 PASS(新增用例计入)
- [ ] **Step 6: Commit** — `git commit -am "feat(ch05): ReAct 主力 Agent——图内手绘环/双停止条件/suggest_actions 控制工具"`

---

### Task 6: 固定回复节点 + log_turn 节点

**Files:**
- Create: `app/graph/nodes/replies.py`、`app/graph/nodes/turn_log.py`(命名避让标准库 `logging`)
- Test: `tests/test_graph_replies.py`

**Interfaces:**
- Consumes: Task 2 常量;`SessionStore.append(cid, messages)`;`config["configurable"]["thread_id"]`
- Produces:
  - `async def chitchat_reply(state, writer)`:`writer({"type":"reply","text":CHITCHAT_REPLY,"kind":"chitchat"})`;返回 `{"reply_text": CHITCHAT_REPLY, "messages": [AIMessage(CHITCHAT_REPLY)], "turn_messages": [AIMessage(CHITCHAT_REPLY)]}`
  - `async def complaint_reply(state, writer)`:同款发 `reply(kind=complaint)` + `writer({"type":"actions","options":["human","ticket"],"reason":"complaint"})`;返回含 `suggested_actions: ["human","ticket"]`
  - `async def fallback_reply(state, config, writer)`:发 `reply(kind=fallback)` + `writer({"type":"low_conf","conversation_id":thread_id,"source":"retrieval_low_conf"})`(池已由检索闸落库,只补信号)
  - `def make_log_turn(store) -> node`:`store.append(thread_id, state.get("turn_messages", []))` 包 try/except(`logger.warning`,不抛);`logging.info("[node:log_turn] route=%s intent=%s steps=%s tokens=%s")`;返回 `{}`
- 消息落库分工(已定,别改):每个产消息节点自己同时写 `messages` 与 `turn_messages`;log_turn 只持久化+打日志

- [ ] **Step 1: 写失败测试**:三出口各断言事件 dict 逐字段;`log_turn` 用 `InMemorySessionStore` 断言 `get_history` 收到 turn_messages;store.append 抛异常时 `log_turn` 不抛(try/except 生效)
- [ ] **Step 2: 确认失败** → **Step 3: 实现** → **Step 4: 确认通过**
- [ ] **Step 5: Commit** — `git commit -am "feat(ch05): 固定回复三出口 + log_turn 落库节点(best-effort)"`

---

### Task 7: build_graph 组装

**Files:**
- Create: `app/graph/builder.py`
- Test: `tests/test_graph_builder.py`

**Interfaces:**
- Consumes: Task 3–6 全部节点与路由函数
- Produces:
  - `def build_graph(*, llm: BaseChatModel, settings: Settings, store: SessionStore, checkpointer=None, intent_llm: BaseChatModel | None = None) -> CompiledStateGraph`(`intent_llm` 缺省取 `llm`;`checkpointer` 缺省 `InMemorySaver()`)
  - 拓扑(逐条 add_edge/add_conditional_edges,名字逐字):`START→resolve_ctx→classify_intent`;`add_conditional_edges("classify_intent", route_by_intent)`;`retrieve_knowledge→confidence_gate`;`add_conditional_edges("confidence_gate", gate_route)`;`add_conditional_edges("agent", route_after_agent)`;`tools→agent`;三固定出口→`log_turn`;`log_turn→END`

- [ ] **Step 1: 写失败测试**(端到端场景,`graph.ainvoke` + fake toolkit;ScriptedChatModel 按「意图 JSON → agent 输出」次序给 scripted)
- 场景用例:
  - `test_chitchat_end_to_end`:意图闲聊 → 终态 `reply_text==CHITCHAT_REPLY`、store 历史含 human+AI(reply)、agent 节点未执行(model.seen 只有一次意图调用)
  - `test_complaint_end_to_end`:终态 `suggested_actions==["human","ticket"]`(经 `astream(stream_mode="custom")` 收 events 断言 reply+actions 次序)
  - `test_knowledge_blocked_end_to_end`:意图商品咨询 + fake query_faq 返回 hint → 终态 `evidence_ok is False`、`reply_text==FALLBACK_REPLY`、agent 未执行
  - `test_knowledge_pass_end_to_end`:fake query_faq 返回证据 → scripted agent 最终答案引用证据;终态 messages 含最终 AIMessage
  - `test_business_multi_step_end_to_end`:意图物流 → scripted[tool_calls 查订单, tool_calls 查物流, 最终答] + 两个假业务工具 → 终态 `agent_steps==3`、messages 含两条 ToolMessage(验收 5 的测试面)
- [ ] **Step 2: 确认失败** → **Step 3: 实现**(纯组装,无新逻辑) → **Step 4: 确认通过**
- [ ] **Step 5: Commit** — `git commit -am "feat(ch05): build_graph——七节点三条件边组装(四出口端到端测试钉)"`

---

### Task 8: GraphChatService 服务层桥

**Files:**
- Create: `app/services/graph_service.py`
- Test: `tests/test_graph_service.py`

**Interfaces:**
- Consumes: Task 7 `build_graph` 产物;`SessionStore`;`trim_history`;Task 2 `Toolkit`
- Produces(替代 ChatService 的对外面,routes_chat 靠它):
  - `class GraphChatService: __init__(self, graph, store: SessionStore, settings: Settings, toolkit_builder: Callable[[str, str], Toolkit])`
  - `async def ensure_conversation(self, cid_hint: str | None, user_id: str) -> str`(透传 store)
  - `async def stream_reply(self, conversation_id: str, message: str) -> AsyncIterator[dict]`:
    1. `toolkit = toolkit_builder(cid, message)`;`config = {"configurable": {"thread_id": cid, "toolkit": toolkit}}`
    2. 重灌:`snapshot = await graph.aget_state(config)`;`seed = []` 若 `snapshot.values.get("messages")` 否则 `trim_history(await store.get_history(cid), settings.history_token_budget)`
    3. input **显式给全键**:`{"messages": [*seed, HumanMessage(message)], "user_message": message, "resolved_question": "", "intent": None, "route": None, "evidence": None, "evidence_ok": None, "reply_text": None, "agent_steps": 0, "agent_tokens": 0, "suggested_actions": [], "turn_messages": []}`
    4. `async for chunk in graph.astream(input, config, stream_mode="custom")`:解包出事件 dict `yield` 出去(`chunk` 形态 `{type:"custom", data:...}` 或直接 dict——以首个失败测试实际形态为准,实现注记写明看到的形态)
    5. 正常耗尽 → 结束;`finally`:若流**未**正常走完(astream 中途抛/GeneratorExit)且已累计 delta 文本 → `store.append(cid, [HumanMessage(message), AIMessage(已流出文本)])`(ch01 部分保存契约;正常完成时 log_turn 已落库,finally 跳过)

- [ ] **Step 1: 写失败测试**(真 build_graph + ScriptedChatModel + InMemorySessionStore)
  - `test_rehydrate_seeds_history_into_llm`:store 先 append 两轮历史 → 新 service(新 InMemorySaver)发第三条 → `model.seen[0]` 含历史消息文本
  - `test_normal_turn_persists_via_log_turn_not_service`:正常走完 → store 历史 = 完整轮(human+中间+最终),service finally 无重复追加
  - `test_aborted_stream_saves_partial_text`:`fail_at` 中途炸 → store 仍新增 [human, AIMessage(部分文本)]
  - `test_events_yielded_verbatim`:闲聊题 → `stream_reply` 逐条 yield 出 reply 事件
- [ ] **Step 2: 确认失败** → **Step 3: 实现** → **Step 4: 确认通过**
- [ ] **Step 5: Commit** — `git commit -am "feat(ch05): GraphChatService——checkpointer 重灌/事件桥/断连部分保存"`

---

### Task 9: 路由与装配重构(整体替换)

**Files:**
- Modify: `app/api/routes_chat.py`(类型注释换 `GraphChatService`,逻辑零改动)、`app/main.py`(装配重构)、`app/tools/__init__.py`(加 `build_toolkit`,保留 `build_tools` 至 Task 9 内删除)
- Delete: `app/services/chat_service.py`、`tests/test_chat_service.py`、`tests/test_chat_service_tools.py`(覆盖面已由 Task 5/7/8 图测试接管)
- Modify: `tests/test_chat_api.py`(事件断言改图形态)、`tests/test_app_assembly.py`
- Test: 改动文件自身

**Interfaces:**
- Consumes: Task 8 GraphChatService;Task 2 Toolkit
- Produces:
  - `def make_toolkit_builder(session_factory, settings, low_conf_sink) -> Callable[[str, str], Toolkit]`:`(cid, user_message) → Toolkit(business_tools=[query_order, query_product, query_logistics], query_faq=make_query_faq(session_factory, settings, low_conf_sink=low_conf_sink, conversation_id=cid, user_message=user_message), low_conf_sink=low_conf_sink)`(放 `app/tools/__init__.py`,与 build_tools 同款式)
  - `create_app` 签名:`tools_builder` 参数改 `toolkit_builder: Callable[[str, str], Toolkit] | None`;装配:生产形态 `graph = build_graph(llm=llm, intent_llm=get_chat_model(settings, temperature=0), settings=settings, store=store)` + `GraphChatService(graph, store, settings, make_toolkit_builder(...))`;InMemory 形态 `toolkit_builder` 缺省 `lambda cid, msg: Toolkit([], None, None)`
  - routes_chat 502/503/生成器 aclose 契约逐行保留

- [ ] **Step 1: 更新 `tests/test_chat_api.py`**:ScriptedChatModel 的 scripted 改为「意图 JSON + 回复」次序;闲聊/业务两用例断言帧序(meta→reply(chitchat)→done 与 meta→delta…→done);low_conf/sources 帧由 fake toolkit 驱动
- [ ] **Step 2: 跑确认红** — `uv run pytest tests/test_chat_api.py -q`
- [ ] **Step 3: 装配重构 + 删旧编排**(`build_tools`/`chat_service.py` 删除;`grep -r "chat_service\|build_tools" app/ tests/` 清点残留引用,仅 `low_confidence_sink` 的注释提及可留)
- [ ] **Step 4: 全量单测** — `uv run pytest -q -m "not integration"`,Expected: 全 PASS
- [ ] **Step 5: Commit** — `git commit -am "refactor(ch05): LangGraph 图整体替换 ChatService 编排,/api/chat 唯一编排"`

---

### Task 10: 工单端点 /api/tickets

**Files:**
- Create: `app/api/routes_tickets.py`
- Modify: `app/main.py`(生产形态挂载,紧邻 kb router 条件)
- Test: `tests/test_tickets_api.py`(integration 标记,真 MySQL)

**Interfaces:**
- Consumes: `make_create_ticket(session_factory, cid:int)`(ch02 原件,语义=写 tickets 表+会话置已转人工)
- Produces: `POST /api/tickets` body `{"conversation_id": str, "description": str, "ticket_type": "售后"|"投诉"|"咨询"}` → `200 {"ticket_no": str, "message": str}`;conversation_id 非数字串 → 400;工具失败 → 503

- [ ] **Step 1: 写失败测试**(真库:先插一通会话拿数字 id,POST 后查 tickets 行与 conversations.status;跑后按具体 ticket_no 删除清理)
- [ ] **Step 2: 确认失败** → **Step 3: 实现**(内部 `await make_create_ticket(session_factory, int(cid)).ainvoke({...})`,`json.loads` 结果回 200) → **Step 4: 确认通过**(`uv run pytest tests/test_tickets_api.py -q`)
- [ ] **Step 5: Commit** — `git commit -am "feat(ch05): /api/tickets 端点——复用 ch02 建单工具,前端建工单按钮后端面"`

---

### Task 11: 前端 reply/actions 渲染 + 双按钮

**Files:**
- Modify: `app/static/index.html`(SSE 事件处理段 ~line 799 起加两个分支 + CSS 两小段)

**Interfaces:**
- Consumes: Task 6/5 的 `reply`/`actions` 事件;`POST /api/tickets`
- 行为逐条(全部原生 JS,风格随现文件):
  - `ev.type === "reply"`:在当前回合创建助手气泡一次性渲染 `ev.text`(复用现有 `renderMD`),不逐字
  - `ev.type === "actions"`:当前气泡下渲染按钮组;`ev.options` 含 `"human"` 才有「转人工」钮、含 `"ticket"` 才有「建工单」钮
  - 点「转人工」:追加系统样式气泡「已转接人工客服」→ 追加客服气泡「您好,我是客服小猫,请问有什么可以帮您的」;**零网络请求**;该钮置灰
  - 点「建工单」:`POST /api/tickets {conversation_id, description: 触发建议的用户消息原文, ticket_type: "投诉"}`(agent 建议场景 ticket_type 传「咨询」)→ 成功气泡显示「工单已创建:{ticket_no}」,失败显示「建单失败,请稍后再试」;该钮置灰;另一钮不受影响
  - 两钮互不绑定;都不点继续发消息 = 普通对话
- [ ] **Step 1: 改 HTML/JS/CSS**(按上述逐条;conversation_id 取现有全局)
- [ ] **Step 2: 抽取内联脚本 `node --check`**(先例:ch04 G3 协调者复跑的同款手法),Expected: 语法通过
- [ ] **Step 3: 手工验收清单**(起服务,浏览器):投诉题出双钮 → 点转人工见两段气泡且 DevTools 网络面板无请求 → 刷新重发投诉题点建工单见工单号且 MySQL tickets 表新增行 → 两钮各点后自身置灰 → 不点继续聊天正常
- [ ] **Step 4: Commit** — `git commit -am "feat(ch05): 聊天页 reply/actions 事件渲染 + 转人工/建工单独立按钮"`

---

### Task 12: README + 全量验证 + 验收演示

**Files:**
- Modify: `README.md`(ch05 段:启动、五条验收的复现命令、测试命令)、`dev-notes` 由协调者另记(不在本任务)

- [ ] **Step 1: README ch05 段**(置顶,沿用既有章节文档风格:验收命令可复制可 grep)
- [ ] **Step 2: 全量测试** — `NO_PROXY='*' no_proxy='*' uv run pytest -q`,Expected: 全 PASS(集成含真库;跑后知识库恢复演示态:`uv run python -m app.jobs.build_knowledge --rebuild`,测试清空惯例沿用 ch04)
- [ ] **Step 3: 五条验收 live 演示**(服务起 8000,逐条命令+观察点写进 dev-notes 由协调者做):
  1. 政策题「退货政策是什么」→ 服务端日志见 `[node:retrieve_knowledge]` 与意图路由行
  2. 「订单 1001 的物流到哪了」→ SSE tool 帧 query_logistics
  3. 「我要投诉」→ 前端双钮,行为分离(Task 11 已验,此处复核)
  4. 「在吗」/「你好呀」→ 固定话术
  5. 「订单 1001 买的什么,现在到哪了」→ 日志 `agent_steps>=2`、两条 tool 轨迹
- [ ] **Step 4: Commit** — `git commit -am "docs(ch05): README 验收与启动文档"`

---

## 自审记录(writing-plans self-review)

- **Spec 覆盖**:spec §3 拓扑→Task 7;§4 State→Task 2;§5 ReAct→Task 5;§6 SSE→Task 5/6/8;§7 前端→Task 11;§8 工单端点→Task 10;§9 模块→Task 2/9;§10 重启恢复→Task 8;§11 错误处理→Task 3/4/5/6/8 各自兜底用例;§12 测试→各任务;§13 验收→Task 12。无缺口。
- **类型一致**:`Toolkit`/`ChatGraphState`/节点签名在各 Interfaces 块逐字对齐;`make_classify_intent(llm)` 与 `build_graph(intent_llm)` 对齐;`LOW-CONF sink` 调用签名与 `LowConfSink` Protocol 对齐。
- **Review Focus 钉位**:1→Task 3;2/3→Task 8;4/5→Task 5。
- **比例**:计划以签名+测试名+断言为主,无成段实现转录。
