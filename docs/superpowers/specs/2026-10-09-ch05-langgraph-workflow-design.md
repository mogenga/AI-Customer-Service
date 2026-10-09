# ch05 LangGraph Workflow 确定性编排 + ReAct 主力 Agent 设计文档

- 日期:2026-10-09
- 状态:brainstorm 两部分设计已用户确认,spec 评审待过
- 前置:ch02 五件套工具(查订单/商品/物流、query_faq、create_ticket)、ch04 检索器与检索闸(query_faq 工具本体)、SessionStore/ToolRegistry/low_conf_sink 均复用不重写
- 分支:沿用章节惯例建 `ch05-langgraph-workflow`(不做 worktree)

## 1. 目标与非目标

### 目标

1. **祛魅热身**:`scripts/naive_agent_loop.py` 纯手写裸 Agent 循环(不走任何框架的编排:调 LLM → 有 tool_calls 就执行回灌 → 没有则收敛),看清 Agent 本质是带工具的循环;命令行可跑、入库留档,与线上代码隔离
2. **图骨架**:`指代消解 → 意图识别 → 按意图分流 → 知识检索 → 置信度闸 → 主力 Agent → 日志记录` 的 LangGraph StateGraph,LangGraph 1.x(现锁 1.2.11),SSE 流式不丢
3. **写死分流**:分流规则在代码里,不进 prompt。七类意图归四出口:
   - 知识类(商品咨询、退款退货):强制先 RAG 检索 → 置信度闸 → 证据够才进 Agent(退款退货 Agent 仍可自调订单工具)
   - 业务数据类(物流、订单、售后):不预检索,直进 Agent 自调工具
   - 投诉:不进 Agent,固定安抚话术 + 回复携带「转人工」「建工单」可选建议,后端不自动执行
   - 闲聊:固定话术;意图识别这一次 LLM 调用每条消息都要过,「不花模型调用」指闲聊出口之后零模型调用
4. **ReAct 主力 Agent**:图内手绘 Agent⇄Tools 循环(不用 create_react_agent 预制件);简单问题一次工具调用收敛,复杂问题多步,缺信息追问用户;步数 + token 双停止条件;工具复用 ch02(查订单/商品/物流),本章不新写业务工具
5. **状态与持久化双轨**:LangGraph State 贯穿 + 自带 InMemorySaver checkpointer(按 thread_id=conversation_id);MySQL 经 log_turn 节点继续全量落消息(ch02 事实源契约不破,挖矿/台账数据源不断);重启丢 checkpointer 状态时从 MySQL 回灌历史种子
6. **编排整体替换**:LangGraph 图成为 `/api/chat` 唯一编排,chat_service.py 手写编排退役;SSE 事件协议向后兼容并扩展
7. **转人工/建工单分离**:两者独立、交用户前端自选、后端不自动执行;转人工纯前端模拟;建工单走新端点复用 ch02 工具写 tickets 表;都不点就当普通对话继续

### 非目标(本章不做)

- 意图识别与指代消解正式版(下一步章节的事;本章指代消解节点透传,意图识别用简单 prompt)
- 上下文管理策略升级、MCP 接入、飞轮入库
- 正式的置信度模型(本章最简闸:证据覆盖度/检索分数阈值;正式版留给可观测章节)
- 真人客服系统对接(转人工是前端模拟效果)

### 验收标准

1. 问政策类问题,日志能看到强制检索节点被走到(结构化日志 `[node:retrieve_knowledge]` 等)
2. 问「订单 1001 的物流到哪了」,Agent 自己调工具作答
3. 说「我要投诉」,前端出现「转人工」「建工单」两个独立按钮;点「转人工」显示「已转接人工客服」并蹦出客服小猫问候;点「建工单」才写 tickets 表;都不点继续正常对话、无任何动作
4. 闲聊拿到固定话术
5. 一个要先查订单再查物流的复杂问题(如「订单 1001 买的什么,现在到哪了」),能看到 ReAct 走了不止一步

## 2. 决策记录(brainstorm 定稿,用户逐项拍板)

| 决策点 | 结论 | 用户原话/选择 |
|---|---|---|
| 持久化 | 双轨:InMemorySaver 管图状态恢复点,MySQL 日志节点管消息事实源 | 选「双轨:checkpointer + MySQL 日志节点」 |
| 裸循环落点 | `scripts/naive_agent_loop.py` 独立脚本入库 | 选「scripts/ 独立脚本,入库」 |
| 编排去留 | 整体替换,`/api/chat` 唯一编排;ch01-ch04 编排类测试重写为图测试 | 选「整体替换,/api/chat 唯一编排」 |
| ReAct 形态 | 图内手绘 Agent⇄Tools 环,不用预制件 | 选「图内手绘 ReAct 环」 |

## 3. 图拓扑

```
START
  ▼
resolve_ctx      指代消解(本章透传:resolved = 原话)
  ▼
classify_intent  意图识别(temperature=0 LLM → JSON {"intent": 七类之一};解析失败兜底「商品咨询」走知识路)
  ▼  route_by_intent(代码写死映射)
  ├─ 商品咨询/退款退货 ──► retrieve_knowledge
  ├─ 物流/订单/售后 ────► agent(直进,不预检索)
  ├─ 投诉 ─────────────► complaint_reply
  └─ 闲聊 ─────────────► chitchat_reply

retrieve_knowledge   程序化调用 query_faq 工具本体(改写→hybrid→重排→检索闸→落池全继承)
  ▼
confidence_gate      最简闸:results 非空即过;hint(零召回/低分,阈值沿用 rerank_refusal_threshold)即拦
  ▼ gate_route
  ├─ 过 ──► agent(证据清单连同问题进 prompt)
  └─ 拦 ──► fallback_reply(池已由检索闸落库,补发 low_conf 事件)

agent ⇄ tools        ReAct 环:agent 出 tool_calls → tools 执行回灌 → 回 agent
  │ agent 最终文本(含对用户的追问,自然结束本轮)
  ▼
log_turn             所有出口汇合:turn_messages 落 MySQL + 结构化日志
  ▼
END
```

- 节点:resolve_ctx / classify_intent / retrieve_knowledge / confidence_gate / agent / tools / complaint_reply / chitchat_reply / fallback_reply / log_turn
- 条件边三条:`route_by_intent`(classify 后)、`gate_route`(gate 后)、agent 后「有 tool_calls 且未超限 → tools,否则 → log_turn」
- 固定边:retrieve→gate、tools→agent、四回复出口→log_turn、log_turn→END

## 4. State(TypedDict)

| 键 | 类型 | 说明 |
|---|---|---|
| `messages` | `Annotated[list, add_messages]` | 全程对话线程,checkpointer 跨轮累积;LLM 调用前用既有 `trim_history` 控预算 |
| `user_message` / `resolved_question` | `str` | 本轮原话 / 消解输出(本章两者相等) |
| `intent` / `route` | `str \| None` | 意图与分流结果 |
| `evidence` | `list[dict] \| None` | query_faq 出参(n/chunk_id/section_path/question/answer/category/score,形状与 ch04 sources 一致) |
| `evidence_ok` | `bool \| None` | 闸判 |
| `reply_text` | `str \| None` | 闲聊/投诉/兜底三出口固定话术 |
| `agent_steps` / `agent_tokens` | `int` | ReAct 步数与累计 token(usage_metadata 累计) |
| `suggested_actions` | `list[str]` | `"human"` / `"ticket"` 子集 |
| `turn_messages` | `Annotated[list, add]` | 本轮新增消息(log_turn 精确落库,不做差集) |

## 5. ReAct 环

- **agent 节点**:流式调 LLM——无 tool_calls 则 delta 逐 token 吐;有 tool_calls 则不吐正文,攒完整 AIMessage 进环
- **停止条件(双闸)**:`agent_steps ≥ MAX_AGENT_STEPS`(缺省 5)或 `agent_tokens ≥ MAX_AGENT_TOKENS`(缺省 20000)→ 下一次 agent 调用**不绑工具**强制收敛:已有信息能答则答,不能答则明说并建议转人工(suggest_actions)
- **条件边**:「有 tool_calls 且未超限 → tools;否则 → log_turn」
- **工具集**:`query_order` / `query_product` / `query_logistics`(ch02 原件)+ `suggest_actions`(唯一新增,**控制类非业务工具**:入参 `["human","ticket"]` 子集,只把建议写进 State,零后端动作)。`create_ticket` 从 agent 工具集移除——建单权移交前端按钮
- **缺信息追问**:agent 不调工具直接输出问句即为追问,本轮自然结束,下一轮经 checkpointer 续上下文
- **tools 节点**:内部复用 `ToolRegistry`(超时/重试/错误兜 JSON,永不向编排层抛异常契约不变),执行 tool 状态帧经 writer 发 SSE

## 6. SSE 事件协议(兼容扩展)

既有 `meta / delta / tool / sources / low_conf / error / done` 全保留、语义不变,新增两种:

| 事件 | 时机 | 载荷 |
|---|---|---|
| `actions` | 投诉出口;或 agent 经 suggest_actions 建议 | `{"options": ["human", "ticket"], "reason": str}` |
| `reply` | 闲聊/投诉/兜底三出口(一次性完整文本,非 delta) | `{"text": str, "kind": "chitchat"\|"complaint"\|"fallback"}` |

- 投诉 = `reply(complaint)` 安抚 + `actions(["human","ticket"])`
- agent 建议 = delta 正文 + `actions`(子集可只含一项)
- 兜底 = `reply(fallback)` + `low_conf`(检索闸已落池,信号补发)
- 闲聊 = `reply(chitchat)`,其后直接 `done`
- `sources` 从 retrieve_knowledge 发(形状不变,前端角标零改动);`low_conf` 语义同 ch04
- **自评闸保留**(ch04 行为连续性):agent 最终文本以「【无法回答】」开头 → 落池(source=self_check);检测随编排迁移,置于 agent 收尾处,知识路 system prompt 沿用 marker 约定(从 prompts/chat.py 演化时不丢该规则)

**实现机制**:各节点经 `get_stream_writer()`(langgraph.config,Python ≥3.11 async 可用)发事件 dict;路由层 `graph.astream(input, config, stream_mode="custom")` 逐条转 SSE 帧。502/503 语义、生成器 aclose 契约、error 事件兜底与 routes_chat.py 现状一致。

## 7. 前端(index.html 增量)

- 收到 `actions` → 气泡下渲染**两个独立按钮**「转人工」「建工单」;只渲染后端给过的;互不绑定,都不点就继续正常对话
- 点「转人工」:纯前端模拟——追加系统样式气泡「已转接人工客服」,再追加客服气泡「您好,我是客服小猫,请问有什么可以帮您的」;不发任何请求
- 点「建工单」:`POST /api/tickets {conversation_id, description, ticket_type}` → 展示工单号确认;description 取触发建议的用户消息要点;ticket_type:投诉场景传「投诉」,其余(agent 建议)缺省「咨询」
- 按钮点击后置灰(防重复建单/重复转接),对话继续不受影响

## 8. 工单端点(唯一新 HTTP 面)

`POST /api/tickets`:内部直接调用 ch02 `make_create_ticket` 工具本体(写 tickets 表 + 会话置「已转人工」,语义与模型调用完全一致),不新写业务逻辑。转人工按钮不碰任何后端。

## 9. 模块布局与依赖

```
app/graph/                  新包
  state.py                  State 定义
  nodes/                    resolve_ctx / classify_intent / retrieve / gate / agent / tools / replies / log_turn
  builder.py                build_graph() → compile(checkpointer=InMemorySaver())
  prompts.py                意图识别 prompt、agent 知识路/业务路 system prompt(从 prompts/chat.py 演化)
app/api/routes_tickets.py   新端点
scripts/naive_agent_loop.py 裸循环热身(入库)
```

- `pyproject` 显式加 `langgraph>=1.2`(现为 langchain 1.4 传递依赖,升级为直接依赖,锁现状 1.2.11)
- `chat_service.py` 编排退役:`trimmer`、自评闸 marker 检测等仍被引用的部件迁入图节点后原文件删除;`SessionStore` / `ToolRegistry` / `low_conf_sink` 原样复用
- 裸循环脚本:原生 httpx 直调 OpenAI 兼容 chat completions(不包 langchain 模型壳),工具声明用手写 JSON schema、执行分发到 ch02 工具对象(`.ainvoke`,框架只当函数库);CLI:`python scripts/naive_agent_loop.py "问题" [--max-steps N]`
- 装配:`create_app` 注入面沿用(store/session_factory/tools_builder 注入 → InMemory 测试形态;缺省 → 生产形态),图在装配期 compile 一次复用;意图识别/agent 用注入 chat_model,fake 可换

## 10. 重启恢复

每轮 invoke 前服务层 `graph.get_state(thread_id)` 查空(checkpointer 进程内丢失)→ 从 MySQL SessionStore 回灌历史消息种子(经 trim)。MySQL 仍是事实源,checkpointer 是运行时状态与恢复点,重启不丢对话。

## 11. 错误处理

- 意图识别 JSON 解析失败 → 兜底「商品咨询」走知识路(RAG+闸保护,最安全出口);意图 LLM 调用失败 → 同款兜底
- agent 流中异常 → `error` 事件,已生成部分照旧落库(ch01 契约);tools 节点沿用 ToolRegistry 永不抛契约
- log_turn 落库失败 → 记日志不阻断(消息已进 checkpointer,不丢话轮)
- checkpointer 回灌失败(DB 也不可用)→ 现有 503 语义

## 12. 测试策略(TDD,假 LLM/假检索注入,沿用 create_app 注入风格)

- 意图分流表:七类意图 × 路由出口参数化(fake 意图节点,断言条件边落点)
- 闸:证据空/hint → 拦截不进 agent、发 fallback+low_conf;证据非空 → 进 agent 且 prompt 含证据
- ReAct 环:fake LLM 序列(先 tool_calls 后收敛)断言多步轨迹;步数/token 超限断言强制收敛不绑工具
- SSE 协议:InMemory 形态起 app,断言帧序(meta/reply/actions/sources/low_conf/delta/done)
- 工单端点:真库集成测试(写 tickets 表 + 会话状态),跑后清理
- 回归:编排类旧测试按图重写(消息落库/trim/SSE 兼容);非编排类(检索器/重排/repo/工具)零改动
- 裸循环脚本:冒烟用假服务,不进 pytest 主链
- 测试副作用:知识表清理/恢复惯例沿用 ch04(跑后 `build_knowledge --rebuild` 恢复演示态)

## 13. 验收映射

| 验收 | 实现点 |
|---|---|
| 1 政策题见强制检索节点 | 结构化日志 `[node:retrieve_knowledge]` + 意图路由日志 |
| 2 订单物流题自调工具 | 业务路直进 agent,tool 事件帧 |
| 3 投诉双按钮行为分离 | complaint_reply + actions 事件 + 前端两按钮 + /api/tickets |
| 4 闲聊固定话术 | chitchat_reply,意图识别之外零模型调用 |
| 5 复杂题多步 | 「订单 1001 买的什么,现在到哪了」→ agent⇄tools ≥2 步,日志可见步数 |
