# ch06 分流器正式版设计文档(意图识别 / 指代消解 / Query 扩写 / 售后确定性子流程)

- 日期:2026-10-18
- 状态:brainstorm 已确认,spec 落盘待用户复核后转计划
- 前置:ch05 LangGraph 主图(`resolve_ctx → classify_intent → route_by_intent → 四出口`)、
  ch04 `query_faq`/检索器/检索闸、ch02 业务三件套工具与 tickets 表
- 分支:`ch06-intent-routing`

## 1. 目标与非目标

### 目标

1. **指代消解 + Query 改写**:用 LLM 结合对话历史,把「它能退吗」补全成不依赖上下文也能
   看懂的问题;已完整的问题原样透传,不强行改写;口语归一成标准问法。任何失败回退原话。
2. **意图识别(LLM prompt 路线)**:prompt 四件套——八类枚举(七业务 + 其他)、强制 JSON
   `{intent, confidence}`、边界 few-shot、「其他」兜底。默认大模型;可选小模型先判,
   置信度低再升级大模型重判一次。不训分类模型。
3. **Query 扩写**:退款退货/售后且订单相关时,把一句问题扩成多条侧重点不同的检索查询
   (强制 JSON `{queries: [...]}`),多路检索后按 chunk_id 去重合并;只在检索侧现查现用,
   知识库不拆存多份;简单 FAQ 与纯政策咨询不扩。
4. **售后确定性子流程**:槽位判定 → 订单相关则取订单数据(缺单号弹订单卡片)→ Query 扩写
   + 强制政策检索 → 主力 Agent 只判断「这一单能不能退/怎么办」;纯政策问法走普通知识路。
5. **槽位处理**:缺订单号不让模型猜,`interrupt()` 弹出聊天流内订单卡片,用户点选后
   `Command(resume=...)` 续跑;退款原因不追问,提交退款单时从固定类目里选;需求澄清留在
   主力 Agent。
6. **前端配套**:订单卡片可点选、自动回填、流程接着走;退款单为内联表单,原因固定下拉。

### 非目标(本章不做)

- 微调小模型 / BERT 做意图分类
- 跨会话记忆
- 新建订单表 / 退款表(订单走固定 mock 源,退款复用 tickets 表)
- 中断现场持久化(仍用 InMemorySaver,进程重启后 resume 返回 409 由前端提示重新提问)
- 前端套用 brainstorm/TDD/code review 流程(用户明确 Vibe Coding)

## 2. 决策记录(brainstorm 定稿,用户逐项拍板)

| 决策点 | 结论 | 依据/用户选择 |
|---|---|---|
| 订单选择器数据源 | 固定 mock 订单列表(1001/1002/1003),`query_order`/`query_logistics` 同源 | 选「统一 mock 订单源」 |
| 暂停/恢复 | LangGraph `interrupt()` + `Command(resume=...)` | 选「interrupt + Command(resume)」 |
| 子流程取单 | 按问题指向区分:订单相关才取单,纯政策直接检索 | 选「按问题指向区分」 |
| 退款单落点 | 复用 `tickets` 表(ticket_type=售后),只建单不改会话状态 | 选「复用 tickets 表」「只建单不转人工」 |
| 退款表单时机 | Agent 判定可退后出「申请退款」按钮,再展开表单 | 选「可退时出按钮再展开表单」 |
| 意图兜底 | 新增第八类「其他」,解析失败/LLM 挂掉也落「其他」 | 选「新增其他第八类」 |
| 扩写触发 | 退款退货/售后且订单相关才扩 | 选「按订单相关二分」 |
| 实现方案 | A:主图内联确定性子流程 | 用户回复「A」 |
| 小模型降级 | 默认大模型;配 `INTENT_SMALL_MODEL` 时小模型先判,低置信升级 | 需求书技术栈 |
| 同轮选单续跑 | resume 沿用同一 AI 气泡,不新起一轮 | 实现侧设计 |

## 3. 图拓扑

```
START
  ▼
resolve_ctx             LLM 指代消解 + Query 改写(失败/无 LLM → 原话透传)
  ▼
classify_intent         八类 + confidence(可选小模型 → 低置信升级大模型)
  ▼ route_by_intent
  ├─ 商品咨询/其他 ───────────────► retrieve_knowledge → confidence_gate ─┬─► agent
  ├─ 物流/订单 ───────────────────► agent(业务路,现有 ReAct 环)          └─► fallback_reply
  ├─ 投诉 ────────────────────────► complaint_reply
  ├─ 闲聊 ────────────────────────► chitchat_reply
  └─ 退款退货/售后 ───────────────► after_sales_slot
                                          │
                     ┌────────────────────┼─────────────────────┐
                     │ scope=policy       │ scope=order,有单号  │ scope=order,无单号
                     ▼                    ▼                     ▼
              route=knowledge     after_sales_fetch_order   after_sales_pick_order
                     │                    │                  (interrupt 订单卡片)
                     │                    │                     │ resume: order_id
                     │                    │                     ▼
                     │                    │              after_sales_fetch_order
                     │                    │                     │
                     │                    ▼                     ▼
                     │              after_sales_retrieve ◄──────┘
                     │              (订单相关:扩写+多路检索;   │
                     │               政策:query_faq 单路)      │
                     │                    ▼
                     └────────────► confidence_gate ─┬─► agent(售后专用 prompt)
                                                     └─► fallback_reply

取消选择:after_sales_pick_order resume {"cancelled": true} → after_sales_cancel_reply → log_turn
所有出口 ─────────────────────────────────────────────────► log_turn → END
```

**实现关键(探针实测,勿改)**:
- `after_sales_pick_order` 在 `interrupt()` 前不得发任何 writer 事件或消息——恢复时节点从头
  重跑,interrupt 前的事件会重放,订单卡片会出两次。
- 订单卡片由服务层把 `updates` 流的 `{"__interrupt__": (Interrupt(value=...),)}` 翻译成
  SSE `order_options`;`custom` 事件形状保持原样。
- `turn_messages` 在中断/恢复间不会重复累加(探针:暂停轮 node A 的消息保留,恢复后 node B
  重跑无重复)。

## 4. 状态(ChatGraphState 新增)

| 键 | 类型 | 说明 |
|---|---|---|
| `intent_confidence` | `float \| None` | 意图置信度;解析失败/兜底为 0.0 |
| `after_sales_scope` | `str \| None` | `order` / `policy` |
| `order_id` | `str \| None` | 槽位订单号(resolve 或用户点选回填) |
| `order_data` | `dict \| None` | `query_order` 出参(查到时) |
| `order_lookup_ok` | `bool \| None` | 订单是否查到(False = 不存在/查询失败) |
| `expanded_queries` | `list[str]` | Query 扩写结果(观测/评估) |

意图与路由表:
- `INTENTS = ["商品咨询", "退款退货", "物流", "订单", "售后", "投诉", "闲聊", "其他"]`
- `INTENT_ROUTES`:商品咨询/其他→knowledge,退款退货/售后→after_sales,物流/订单→business,
  投诉→complaint,闲聊→chitchat
- `ROUTE_NODES`:knowledge→retrieve_knowledge,business→agent,after_sales→after_sales_slot,
  complaint→complaint_reply,chitchat→chitchat_reply
- `VALID_ACTIONS = ("human", "ticket", "refund")`

`Toolkit` 尾部追加两个可选字段(位置参 `Toolkit([], None, None)` 保持兼容):
- `after_sales_retrieve: BaseTool | None`——多查询政策检索工具
- `order_options: list[dict] | None`——订单卡片候选(服务层/装配层每轮注入)

## 5. Prompt 契约

### 5.1 指代消解(`RESOLVE_SYSTEM_PROMPT`)

输入:最近 6 条历史(角色: 内容)+ 本轮原话。
输出 JSON:`{"resolved_question": "..."}`。
规则:
- 只补全历史中明确出现过的实体(订单号、商品名、政策名),禁止猜测/编造
- 问题本身完整、指代已明确 → 逐字复制原话
- 口语/模糊问法归一成标准问法,保留关键实体
- 只输出 JSON,不要多余文字

解析:整串 `json.loads` → 首个平衡 `{...}` 块;字段非字符串/空串/异常 → 原话。调用加
`preprocess_timeout_seconds` 超时。

### 5.2 意图识别(`INTENT_SYSTEM_PROMPT`)

八类枚举与边界 few-shot:

| 意图 | 边界说明 | few-shot |
|---|---|---|
| 商品咨询 | 商品本身参数/价格/库存/优惠 | 「这个耳机续航多久」→ 商品咨询 |
| 退款退货 | 退款/退货/换货的申请与进度 | 「我要退了这个订单」→ 退款退货 |
| 物流 | 包裹到哪/多久到/发货进度 | 「1001 到哪了」→ 物流 |
| 订单 | 查订单状态/明细/改订单 | 「订单 1001 买的什么」→ 订单 |
| 售后 | 维修/补发/发票/其他售后 | 「耳机坏了能保修吗」→ 售后 |
| 投诉 | 表达不满、投诉商家/平台 | 「你们服务太差了」→ 投诉 |
| 闲聊 | 与购物无关的寒暄 | 「今天天气真好」→ 闲聊 |
| 其他 | 无法归入以上且不属于闲聊的怪问题/超范围 | 「帮我写一首诗」→ 其他 |

强制 JSON:`{"intent": "<八类之一>", "confidence": 0.0-1.0}`;拿不准就归「其他」,别硬塞。
解析:未知意图/非法 JSON/异常 → `其他` + `confidence=0.0`。

小模型升级(可选):
- `INTENT_SMALL_MODEL` 为空 → 只用大模型
- 非空:小模型先判;`confidence >= INTENT_ESCALATION_THRESHOLD`(默认 0.6)才采用;
  否则/小模型异常 → 大模型重判;大模型异常 → 其他

### 5.3 Query 扩写(`QUERY_EXPAND_SYSTEM_PROMPT`)

输入:已消解问法 + 订单摘要(订单号/状态/商品/签收日期)。
输出 JSON:`{"queries": ["...", "..."]}`,2-4 条,每条 ≤30 字,侧重点不同:
条件 / 时效 / 运费 / 例外 / 流程 / 特殊商品。
解析:仅保留非空字符串、按原序去重、截断到 `after_sales_max_queries`(默认 4);
失败 → `[resolved_question]`。

### 5.4 售后 Agent(`AGENT_AFTER_SALES_SYSTEM_PROMPT`)

注入块:订单数据(订单号/状态/商品/金额/下单时间/签收日期)+ 今天的日期 + 政策证据 [n]。
职责与约束:
- 只判断这一单能不能退/换/维修、依据哪条政策、下一步怎么做
- 不得编造订单数据或政策细节;证据不足以「【无法回答】」开头
- 可退且用户提出申请意图 → 必须调 `suggest_actions(options=["refund"])`
- 需要人工/工单时给 human/ticket;绝不自行建单
- 订单数据缺失(未查到)时如实说明,不猜

售后路由工具面:只绑 `suggest_actions`(订单已预取);`ask` 类问题仍可正常回答。

## 6. SSE 与 API 契约

### 6.1 新增 SSE 事件

`order_options`:`{"type":"order_options","conversation_id":str,"items":[
{"order_id","title","status","amount","signed_at"}]}`。
来源:`updates` 流的 `__interrupt__`(value 形状同 items),服务层翻译,节点不发。

`actions` 扩展:`options` 含 `refund` 时附 `"order_id"`(当前子流程订单号);旧
`human/ticket` 事件形状不变。

暂停轮:`meta` → `order_options` → `done`;前端见 `order_options` 标记暂停,`done` 不挂反馈。

### 6.2 `/api/chat` resume

请求:`{"conversation_id": str|None, "message": str, "user_id": str|None,
"resume": {"order_id": str} | {"cancelled": true} | None}`。
- `resume` 缺省 → 正常新轮(现有逻辑)
- `resume` 存在 → 服务层 `stream_resume`:校验该 thread 有待定中断;无中断 → 409
  `{"detail":"订单选择已失效,请重新提问"}`;有中断 → `astream(Command(resume=...))`
- resume 请求的 `message` 仅用于前端展示,不入图状态;`conversation_id` 必填
- 暂停中收到不带 resume 的新消息 → 服务层丢弃待定 thread(删除 checkpointer 状态)后按
  正常新轮处理(用户放弃选单)

### 6.3 退款端点

- `GET /api/refunds/reasons` → `{"reasons": ["质量问题", "商品破损", "发错货", "少发漏发",
  "七天无理由", "不想要了", "其他"]}`(静态常量,前后端同源)
- `POST /api/refunds {conversation_id, order_id, reason}`:
  - `conversation_id` 数字串校验(isdigit 同款 → 400);`reason` 必须在固定类目内(422/400)
  - `TicketRepo.create(conversation_id, description, "售后")`,description 形如
    `退款申请|订单:1001|原因:质量问题`
  - **不改 conversations.status**
  - 返回 `{"ticket_no", "message"}`;库失败 → 503

## 7. 前端(index.html 增量, Vibe Coding)

- **订单卡片**:`order_options` 帧 → 当前 AI 气泡内渲染卡片列表(订单号/状态/商品/金额);
  点选 → 卡片组置灰、追加用户样式气泡「已选择订单 1001」、清空当前气泡正文、带 resume
  POST `/api/chat`,后续事件继续渲染进同一气泡;成功后 `finishAiTurn` 照常挂反馈
- **暂停态**:`ai.paused=true` 时 `done` 不挂反馈;取消后 `paused=false`
- **退款按钮**:`actions` 含 `refund` → 挂「申请退款」;点击展开内联表单(订单号只读、
  原因下拉、提交/取消);提交成功系统提示「退款申请已提交:工单号 …」并锁定表单
- **暂停中发新消息**:旧气泡的卡片置灰、`paused=false`,后端丢弃待定 thread 后正常处理
- 样式沿用现有像素风(`.act-btn`/`.tool-badge` 同族),不引入新框架

## 8. 模块布局

```
app/graph/state.py               八类意图/路由表/六个新键/Toolkit 两个字段
app/graph/prompts.py             resolve/intent/expand/售后 prompt + 取消话术
app/graph/nodes/preprocess.py    make_resolve_ctx / make_classify_intent(小模型升级)
app/graph/nodes/after_sales.py   slot / fetch_order / pick_order(interrupt) / cancel + 路由函数
app/graph/nodes/agent.py         售后 prompt 选择 / 售后工具面 / refund 动作
app/graph/builder.py             新节点与条件边 + resolve_llm/expand_llm/intent_small_llm 注入
app/knowledge/query_expand.py    expand_query(llm, question, order_summary, max_queries)
app/knowledge/retriever.py       抽 rerank_candidates(行为保持)
app/tools/after_sales.py         make_after_sales_retrieve(多查询→去重→重排→闸→出参)
app/tools/__init__.py            toolkit 装配 after_sales_retrieve / order_options
app/tools/mock_data.py           固定订单 1001/1002/1003 + list_orders
app/services/graph_service.py    custom+updates 流 / 中断翻译 / stream_resume / 丢弃待定
app/api/routes_chat.py           resume 入参 + 409
app/api/routes_refunds.py        GET reasons / POST refunds
app/main.py                      模型注入 / refunds router / toolkit 字段
app/core/config.py               4 个新配置
```

## 9. 错误处理

- 指代消解失败/超时/坏 JSON → 原话透传(增益不是闸门)
- 意图解析失败/LLM 挂 → 「其他」+ confidence 0.0(知识路,闸保护)
- 小模型失败 → 大模型重判;大模型失败 → 其他
- 扩写失败 → `[resolved_question]` 单查询,检索照常
- 订单查询失败/不存在 → `order_lookup_ok=False`,售后 Agent 如实说明,不编造
- 多路检索某一路失败 → 该路丢弃,其余合并;全部失败 → 空证据,闸拦兜底
- interrupt 现场丢失 → resume 409;前端提示重新提问
- 退款端点校验失败 → 400/422;库失败 → 503

## 10. 测试与评估

### 代码任务(TDD)

- 单测:resolve(透传/补全/坏 JSON/超时)、意图(八类/confidence/其他兜底/小模型升级)、
  扩写(解析/去重/上限/降级)、多查询检索(合并去重/闸/落池/n 与 interleave)、售后槽位规则、
  interrupt/resume/取消、图拓扑两分支、服务层流翻译/resume/409/丢弃待定/暂停不落库、
  退款端点、固定订单 mock、配置
- 真库:`test_refunds_api.py` 通路径(integration 标记,跑后清理)
- 回归:ch05 全部测试保持通过;旧「兜底商品咨询」断言改「其他」

### Prompt / 数据任务(评估集替代 TDD)

- `evals/ch06_intent_cases.jsonl`:≥12 组多轮用例(物流→退款→物流、指代补全、怪问题→其他),
  每轮带 `expect_intent` 与 `expect_resolved_contains`
- `evals/ch06_expand_cases.jsonl`:≥8 条售后扩写样例,带 `min_queries`/`expect_any`
- `evals/run_ch06_eval.py`:真模型跑 resolve + intent(+小模型)+ expand,输出逐轮结果与
  意图准确率、解析成功率;退出码 0/1
- 流程:先落评估集跑基线(预期红)→ 改 prompt → 复跑全绿;结果记入 dev-notes

## 11. 验收映射

| 验收 | 实现点 |
|---|---|
| 1 多轮意图/指代全对 | `[node:resolve_ctx]` 日志 + `[node:classify_intent] intent/confidence` 日志;评估集 |
| 2 JSON 稳定/怪问题→其他 | 强制 JSON + 容错解析;「帮我写首诗」→ 其他 |
| 3 「这个能退吗」先补全再走退款子流程 | resolve 补全 → `after_sales_slot` → 订单数据 + sources 帧 |
| 4 浏览器订单卡片/点选续跑/退款表单 | `order_options` 帧 + resume + `POST /api/refunds`;查 tickets 表 |

## 12. 风险与限制

- 中断现场只在 InMemorySaver,进程重启即丢;resume 409,前端提示重新提问
- 订单卡片/订单查询为固定 mock;生产需替换数据源
- 槽位判定是确定性规则(订单号/指代词/政策关键词),边界问法可能误判;规则见 §5,后续可换小模型
- 售后 Agent 只绑 `suggest_actions`,订单缺失时只能如实说明并建议人工/工单
- 扩写每轮最多 4 条查询,每条一次 hybrid+rerank;成本与延迟记录在日志
- 新增「其他」后,旧「解析失败兜底商品咨询」口径改为「其他」(知识路不变)
