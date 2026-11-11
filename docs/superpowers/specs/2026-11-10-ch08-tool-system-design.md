# ch08 即插即用工具系统(MCP 接入 + 统一执行引擎 + 工单确认流)· 设计文档

> 2026-11-10 · brainstorm 定稿待批。上游需求:用户需求书(7 项功能需求 + 技术栈 + 本章不做 + 验收 6 条 + 工作要求 5 条),`sql/ch08.sql` 已给出 `tool_audit_logs` DDL。
> 结构沿用前七章 spec:目标 / 决策记录 / 架构与数据流 / 各面契约 / 模块布局 / 测试与验收映射 / 风险。

## 1. 目标与非目标

**目标**:把工具层从「三个写死的内置函数 + 一个只管超时重试的 ToolRegistry」升级为工具系统——

1. **注册中心**:内置与 MCP 工具一律登记 name / description / JSON Schema / 读写类别 / 来源,合成一份清单;内置在服务启动时登记(插件目录扫描,新工具 = 新文件,不改引擎/图/路由),MCP 每轮连上 Server 现问现拿;清单即 Agent 每轮的绑定面。
2. **参数校验**:执行前按注册的 JSON Schema 统一校验;拦下不抛异常,校验错误包成工具结果回灌,让模型追问或改调。
3. **权限控制**:工具分只读 / 写两类;写工具由执行引擎把关——模型直接发起的写调用引擎一律不执行,必须经前端确认流带确认凭据才放行;MCP 进来的工具一律按只读对待(外部 Server 的用途声明不可信,权限只认我们这侧规则)。
4. **执行引擎**:所有模型发起的工具调用走同一处;统一超时、暂时性故障重试(写操作 0 重试)、三类错误分诊、结果格式化、审计落库。
5. **审计留痕**:每次模型发起的工具调用落 `tool_audit_logs` 一条(含被校验拦、被权限拒的),写审计失败只 warn、绝不反过来拦执行。
6. **MCP 接入**:自建物流 / 售后两个业务 MCP Server(独立进程、Streamable HTTP、Server 内 mock 数据);客服侧用 `langchain-mcp-adapters` 的 `MultiServerMCPClient` 多 Server 接入;物流查询由 MCP 接管,内置 `query_logistics` 从清单下线。
7. **建工单确认流**:`create_ticket` 成为唯一写工具;Agent 信息不全先追问,凑齐后发起 → LangGraph interrupt 弹前端工单预览卡 → 确认后落 `tickets` 表并在回复里带工单号;取消则本次调用按「权限拒绝」审计;ch05 投诉页前端按钮建单老路保持不动。

**非目标**:Skill 机制(只留生态概念);接仓储等更多外部系统;MCP Server 的鉴权/多租户;工具结果语义级裁剪(只做契约级格式化);把工具元数据落库(方案 B,见 §2)。

## 2. 方案取舍

**A. 内存注册表 + 单一执行引擎,演进现有 `ToolRegistry`(选定)**
注册项是进程内 `ToolSpec` 数据类;LangChain `BaseTool` 仍是可调用体,MCP 工具由 adapters 直接转成同形工具,零适配层。审计是唯一必须落库的事实。与现有 `ToolRegistry` 同一条演化线,单测面小。
代价:工具清单不可跨进程管理;但需求未要求。

**B. 工具元数据落 MySQL 登记表**
启动同步内置、MCP 发现后 upsert,Agent 从 DB 读表。换来跨进程可管理,但 callable 与元数据的映射仍在代码里,多一层同步与失败面。需求只要求审计落库,否决。

**售后路工具面修订(用户拍板)**:ch06 曾裁定「售后路业务工具一律不绑,只留 suggest_actions」。本章改为**售后路也绑只读工具**(含 MCP 售后工具),让「我的耳机还在保吗」「退货到哪一步了」由 Agent 直接查;写工具 `create_ticket` 同样绑上(客户明确要求建工单可能在售后路)。统一规则:所有路都绑完整清单 + `suggest_actions`,唯一例外是双停止条件触顶时只绑 `suggest_actions`。

## 3. 决策记录

**D1 注册项 = `ToolSpec`(name / description / parameters / kind / source / mcp_server / tool)**
`parameters` 一律是 JSON Schema 字典:内置从 `BaseTool.args_schema.model_json_schema()` 生成,MCP 取 Server 的 `inputSchema`。构造时三样(名/描述/Schema)缺一即报错——「登记必须带齐三样」是构造期不变式,不是文档约定。`kind ∈ {read, write}`,`source ∈ {builtin, mcp}`。

**D2 注册表是进程内 `ToolCatalog`,生命周期两段**
- 内置:`app/tools/plugins/` 目录 `pkgutil.iter_modules` 全量导入,每个模块暴露 `def build(ctx) -> list[ToolSpec]`。导入失败只 ERROR 日志、跳过该模块,不拦启动。**启动登记一次(快照缓存),每轮装配时再调一次 build 做本轮覆盖**——见 D15。
- `build` 必须纯构造、零外呼、零阻塞(构造 ToolSpec/闭包是微秒级),禁止在 build 里连 DB/HTTP。
- MCP:每轮组装 Toolkit 时对每个 configured Server 调 `MultiServerMCPClient.get_tools(server_name=...)` 取最新清单(现问现拿,满足「Server 加工具只重启该 Server」);刷新失败沿用上次成功快照并 WARN(Server 短暂抖动不导致工具消失)。
- 合并规则:MCP 与内置重名时 **MCP 覆盖内置**并 WARN(物流接管的机制保障);清单内绝不出现两个同名项。

**D3 参数校验前置,拦下回灌**
执行引擎在调用工具前用 `jsonschema.validate(args, spec.parameters)` 校验。失败 → 审计「校验拦下」+ ToolMessage `{"error": "invalid_args", "detail": "<逐条字段错误的中文说明>"}` 回灌,不抛异常、不重试。内置工具自身的 pydantic 校验仍在(双保险),但引擎这一层是统一口径且先发生。

**D4 权限规则:写工具必须带确认凭据,模型无法伪造**
- `spec.kind == "write"` 且 `confirmed is not True` → 引擎**不执行**,返回 `{"error": "permission_denied", ...}` + 审计「权限拒绝」。`confirmed` 只能由 `ticket_confirm` 节点的 resume 分支传入,模型只能产出 `tool_calls`,没有路径伪造。
- MCP 工具一律 `kind="read"`:外部 Server 的 description/用途声明不参与权限判定;写性质的外部工具本章不开放(未来要开,先扩确认流再谈)。
- 写操作恒 0 重试(超时未必没执行,重复执行比失败更糟)。

**D5 超时 / 重试 / 分诊**
- 超时:`asyncio.wait_for`,超时单独归类,审计状态「超时」。
- 重试只给暂时性故障:`asyncio.TimeoutError` / `ConnectionError` / `OSError` / `httpx.TransportError`。参数错误、业务错误、其它异常一律不重试。业务空结果(如 `order_not_found`)是工具正常返回,不算故障、不重试、审计「成功」。
- 错误三分诊:①参数不合法 → `invalid_args`(校验拦下,不执行);②查询落空 → 工具正常返回业务 JSON(`{"error": "order_not_found", ...}`),审计成功、正文如实回灌;③真故障 → `tool_failed` / `timeout`,错误 JSON 回灌。所有错误说明中文,坏消息不粉饰。

**D6 审计只记模型发起的调用,best-effort**
审计点收在 `tools` 与 `ticket_confirm` 两个节点(引擎内注入 audit 回调),程序内部直调(售后 `after_sales_fetch_order`、知识路 `retrieve_knowledge` 直调 `query_faq`)不审计——它们不是模型 tool_call。审计覆盖「进入执行 / 被校验拦 / 被权限拒 / 确认流被放弃」的调用;同一批里排在某写调用之后、根本没轮到执行的调用不落审计(合成回执但未发生调用)。写审计 `try/except` 只 WARN。`conversation_id` 取 thread_id 的数字串(非数字 → NULL)。`result_summary` 截前 500 字符。`retry_count` 记实际重试次数(首次不算)。

**D7 写工具确认走独立 `ticket_confirm` 节点,不塞进 tools 节点**
`tools` 节点逐个消化 tool_calls:只读工具照常执行;遇到写工具先用注册表 Schema 校验参数(不合法 → 同 D3 拦下,不弹卡片),合法则**停止执行后续调用**,把该 tool_call 存 `pending_write_tool_call`,排在它后面、本轮未执行的 tool_calls **各自合成 `{"error": "cancelled", "detail": "已转建单确认,本次未执行"}` 回执**(协议合规:带 tool_calls 的 AIMessage 必须有对应 ToolMessage,缺回执会让下一轮上游 400;这些调用未发生,不落审计)。已执行的只读结果同时入 state。条件边 `route_after_tools`:有 pending 写 → `ticket_confirm`,否则回 `agent`。
`ticket_confirm` 节点(无 writer,interrupt 前零副作用——同 ch06 订单卡片纪律):`interrupt({"type": "ticket_preview", "ticket_type": ..., "description": ...})`;resume `{"confirmed": true}` → 经引擎 `confirmed=True` 执行 `create_ticket`,ToolMessage 回灌 → 回 `agent`;`{"confirmed": false}` 或其它垃圾值 → 审计「权限拒绝」+ ToolMessage「用户取消了本次建单」回灌 → 回 `agent`。执行与拒绝都清空 `pending_write_tool_call`。
**用户放弃预览**(挂起中直接发新消息):`_discard_pending_interrupt` 删 thread 后,该 `create_ticket` 调用按「权限拒绝」补落一条审计(status=「权限拒绝」, error_message 记「用户放弃确认」),再按既有逻辑丢弃 — 引擎侧拒的是「无确认凭据的写调用」,语义同源;补审计失败只 WARN。
为什么不塞进 tools 节点:interrupt resume 时节点从头重跑,同批只读工具会被重复执行;独立节点让重跑范围只覆盖写工具本身(执行在 interrupt 之后)。

**D8 `create_ticket` 回到 Agent 工具面,与前端按钮老路并存**
用 ch02 的 `make_create_ticket(session_factory, conversation_id)` 本体登记为写工具;`tickets` 表与「会话置已转人工」行为不变。ch05 的 `suggest_actions`(ticket 动作用前端按钮 → `POST /api/tickets`,点按钮即确认)保持不动。prompt 区分:投诉流程建议用 `suggest_actions`;客户**明确要求建工单**时调 `create_ticket`,信息不全先追问(缺问题描述/工单类型不许编)。

**D9 前端工单预览卡片(Vibe Coding)**
服务层把 `__interrupt__` 的 value 按 `type` 分派翻译: `order_options`(现有)/ `ticket_preview`(新事件帧)。前端在暂停气泡里渲染预览卡:工单类型 + 问题描述 + 「确认提交」「取消」两个按钮;确认 → `resume: {"confirmed": true}`,取消 → `resume: {"confirmed": false}`,复用现有 resume 通道与同一气泡续跑。卡片组件套用订单卡片样式,前端部分按 Vibe Coding 直接做、不套 TDD。

**D10 MCP Server 形态与出参**
`mcp_servers/logistics_server.py`(端口 8765)与 `mcp_servers/after_sales_server.py`(端口 8766),用 MCP 官方 Python SDK 2.x 的 `MCPServer` + `@mcp.tool()` + `mcp.run(transport="streamable-http", port=...)`。**不复用 `FastMCP` 旧名**(2.x 已更名,以 Context7 复核为准)。

> **勘误(2026-11-11,Task 1/Task 9 实证)**:实际安装/正确的组合是 **mcp 1.30 的 `FastMCP` + `langchain-mcp-adapters` 0.3.2**——adapters 任何已发布版本都不支持 mcp 2.x(0.3.2 元数据显式 `<2`,代码 v1-only),故本项必须锁 1.x;因此在 1.x 线上 `FastMCP` 才是正确名字,下文「不复用 FastMCP 旧名」不成立,原文保留仅作记录。
- 物流:`query_logistics(order_id)`——出参与 ch02 内置同形(承运商/运单号/轨迹事件),复用 `app.tools.mock_data.random_logistics` 的固定订单轨迹,保证与订单 1001-1003 对得上。
- 售后:`query_warranty(order_id)`(在保状态、保修期、保修范围)、`query_return_progress(order_id)`(退货进度节点);各自模块内 mock 生成中文数据,不建表、不接真实系统。
- 工具名与内置重名由 D2 覆盖机制接管,内置 `query_logistics` 从插件清单下线(函数本体保留,`mock_data` 与既有测试仍用)。

**D11 工具结果格式化是契约级,不是语义级**
成功结果正文由工具自己负责精简(内置工具已是;MCP Server 出参约定只给回答必需字段、状态用中文人话、禁内部码);引擎只做:非 str 结果 `json.dumps(..., ensure_ascii=False)`、错误统一 envelope、MCP `isError` 结果归真故障。引擎不改写成功正文。

**D12 配置项(Settings 新增)**
`mcp_logistics_url`(默认 `http://127.0.0.1:8765/mcp`)、`mcp_after_sales_url`(默认 `http://127.0.0.1:8766/mcp`)、`mcp_tool_list_timeout_seconds`(默认 5.0,清单刷新预算)、`mcp_call_timeout_seconds`(默认 10.0,MCP 工具调用超时;内置沿用 `tool_timeout_seconds`)。所有键进 `.env.example`。

**D13 Toolkit 演进:追加 `tool_specs` 映射,`toolkit_builder` 改 async,位置参兼容**
`Toolkit.tool_specs: dict[str, ToolSpec] | None = None` 追加在 dataclass 尾部(既有 `Toolkit([], None, None)` 测试全兼容)。`business_tools` 语义升级为「模型可调用的工具列表」(只读 + 写 + MCP),由注册表产出;`tool_specs` 给执行引擎判 kind/source。`tool_specs` 缺省(None)时引擎按「builtin/只读」兜底——旧单测的裸 fake 工具行为不变。
`toolkit_builder` 签名改为 **async** `Callable[[str, str], Awaitable[Toolkit]]`:MCP 清单每轮现问(`get_tools` 是 async),同步 builder 做不到验收 3 的「下一轮就新鲜」。`GraphChatService.stream_reply`/`stream_resume` 各加一次 `await`;`app/main.py` 生产 builder 与测试注入的 builder 一律改 async(机械改动,计划里单列一个任务统一扫)。`evals/run_tool_eval.py` 若存在同类调用同步改。
`after_sales_fetch_order` 仍从 `business_tools` 找 `query_order`(注册表产出,内含它)。

**D14 prompt 改造**
- 业务 / 售后 prompt 去掉「工具名写死」的绝对句,改为「本轮挂载的工具清单以系统提供为准」;`query_logistics` 名字保留(MCP 接管同名),物流以外的数据源以工具描述为准。
- 新增 `create_ticket` 使用规则:**三条 Agent prompt(业务/知识/售后)都加**——仅客户明确要求建工单时调用;缺问题描述或工单类型先追问,不许编;调用后若前端取消,如实告知未建单。
- 售后 prompt 增加在保 / 退货进度工具的使用指引。
- 投诉路 `complaint_reply` 是固定话术(不进 LLM),**不动**;「帮我建个工单」在意图路会落「其他/知识」,由意图 prompt 的 few-shot 把「要建工单/要转人工记录问题」归到**订单**类(该路直达 Agent),而不是投诉类。详见 D16。
- prompt 改动用标注样例 + 真模型冒烟验证:验收 2/4 的对话即评估样例。

**D15 内置插件两段生命周期:启动快照 + 每轮覆盖(解决 conversation_id 绑定)**
启动时把插件全量 `build(PluginContext(settings))` 的结果登记为**基础快照**;每轮组装 Toolkit 时,`AppPluginRuntime` 以本轮上下文(settings + `session_factory` + `conversation_id`)再调一次各插件 `build`,用本轮结果**覆盖**基础快照里的同名项。这样 `create_ticket` 这类需要会话绑定的插件在本轮 build 里用闭包绑 `conversation_id`,不污染其他会话;纯静态工具每轮 build 返回等价对象,覆盖无感知。
`PluginContext` 字段:`settings: Settings`,`session_factory: async_sessionmaker | None`(None = 无 DB 形态),`conversation_id: str | None`(启动快照时 None)。插件契约文档写死:build 必须纯构造、零外呼、零阻塞。
验收 1 的「新工具只加一个文件」由此仍成立:静态工具只需一个插件模块;需要会话/DB 的工具在 build 里取 `ctx` 字段即可。

**D16 意图 prompt 增加工单 few-shot;知识路也绑全清单**
`INTENT_SYSTEM_PROMPT` 的 few-shot 增加三条:「帮我建个工单,耳机坏了」→ 订单;「我要投诉,顺便建个工单」→ 投诉(投诉优先,安抚话术里含建单引导);「帮我记录一下这个问题」→ 订单。只改 few-shot,不改八类枚举与路由表(INTENT_ROUTES 不动)。「订单」路直达 Agent(带全清单),`create_ticket` 可被调用——验收 4 走这条路。若真模型仍常误判到「其他」,评估样例会暴露,届时候补边界规则(计划阶段先按三条 few-shot 走)。

## 4. 架构与数据流

```figure
┌──────────── 启动期 ───────────┐     ┌──────────── 每轮 ────────────┐
│ app/tools/plugins/*.py       │     │ MultiServerMCPClient         │
│   build(ctx) → [ToolSpec]    │     │   logistics  ──HTTP──┐       │
│          │                   │     │   after_sales ──HTTP─┤       │
│          ▼                   │     │      │ get_tools()   │       │
│   ToolCatalog(内置)          │     │      ▼               │       │
└──────────┬───────────────────┘     │  ToolCatalog(MCP)    │       │
           └──────────┬──────────────┴──────────┬───────────┘       │
                      ▼                         ▼
             合并清单(重名 MCP 覆盖内置) → Toolkit.tool_specs
                      │
                      ▼
   agent ──(tool_calls)──► tools ──┬─ 只读 ─► 执行引擎 ─► ToolMessage
                                   │            │ 校验→权限→超时/重试→格式化
                                   │            └─► tool_audit_logs
                                   └─ 写工具(参数合法)──► ticket_confirm
                                                          │ interrupt 预览卡
                                                          │ resume 确认 ─► 引擎(confirmed) ─► tickets 表
                                                          │ resume 取消 ─► 审计「权限拒绝」
                                                          └──────────────────────► agent
```

图拓扑增量:新增节点 `ticket_confirm`、条件边 `tools → (route_after_tools) → ticket_confirm | agent`、固定边 `ticket_confirm → agent`;state 新增 `pending_write_tool_call: dict | None`(无 reducer,整键覆盖;服务层每轮显式给 None)。

## 5. 各面契约

### 5.1 ToolSpec / ToolCatalog
```python
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict          # JSON Schema
    kind: Literal["read", "write"]
    source: Literal["builtin", "mcp"]
    mcp_server: str | None
    tool: BaseTool
```
`ToolCatalog.register(spec)` 重名规则见 D2;`names()`/`get(name)`/`list()`。插件契约:`app/tools/plugins/<tool>.py` 暴露 `build(ctx) -> list[ToolSpec]`,`ctx` 为 `PluginContext(settings, session_factory, conversation_id)`。`AppPluginRuntime` 负责两段构建(启动快照 + 每轮覆盖,见 D15)。验收 1 的「简单工具」= 新增一个插件模块,不碰任何核心文件。

### 5.2 执行引擎(演进 `app/tools/registry.py`)
```python
class ToolRegistry:                       # 文件与类名保留,内部重写
    def __init__(self, tools, timeout_seconds=5.0, max_retries=2,
                 retry_delay_seconds=0.3, timeouts=None,
                 specs=None,                  # dict[str, ToolSpec];None → 全按 builtin 只读
                 audit=None)                  # async (tool_call, outcome) -> None;None = 不审计
    async def execute(self, tool_call, *, conversation_id=None,
                      confirmed=False) -> tuple[ToolMessage, bool]
```
`execute` 永不抛异常(既有不变式)。执行序:查工具 → 校验 Schema → 权限门(写且未确认 → 拒绝) → 超时/重试 → 格式化 → 审计(终态一条;重试过程中的失败不各记一条,只记终局 + retry_count)。审计 fake 注入可单测时序与字段。

### 5.3 审计仓储
`ToolAuditRepo.log(...)` 单条 INSERT;`app/db/models.py` 增 `ToolAuditLogORM`(对齐 `sql/ch08.sql`,不挂外键)。引擎侧 `try/except logger.warning`,审计失败绝不向上抛。

### 5.4 MCP 客户端封装
`app/tools/mcp_client.py`:`MCPToolSource.build_catalog(settings) -> list[ToolSpec]`(async),内部持 `MultiServerMCPClient` 与上次成功快照;`get_tools(server_name=...)` 并行取两 Server、逐 Server 标 `mcp_server`。Server 未启动只 WARN、清单为空,**该 Server 的上次成功快照原样顶替**,客服服务照常起(验收环境需先起 Server)。刷新预算 `mcp_tool_list_timeout_seconds`(`asyncio.wait_for` 包住整轮刷新),超时按刷新失败处理。

### 5.5 工单确认流
- `ticket_confirm` 预览 value:`{"type": "ticket_preview", "ticket_type": str, "description": str}`。
- 服务层中断翻译按 `value["type"]` 分派,未知类型丢弃(WARN)。
- 前端:`ticket_preview` 帧 → 预览卡(类型 + 描述 + 确认/取消);与订单卡片互斥(同一暂停轮至多一种)。
- 确认后执行结果 ToolMessage 回灌,模型在收尾回复里带工单号(验收 4)。

### 5.6 前端老路不动
`POST /api/tickets` 与 `actions` 帧的「建工单」按钮、`POST /api/refunds`、订单卡片均不改语义。

## 6. 模块布局

```text
app/tools/catalog.py           ToolSpec / ToolCatalog / PluginContext / 插件发现 / AppPluginRuntime
app/tools/plugins/__init__.py
app/tools/plugins/business.py          query_order / query_product(内置)
app/tools/plugins/ticketing.py         create_ticket(write;build 里用 ctx.conversation_id 绑会话)
app/tools/registry.py          执行引擎(重写)
app/tools/audit.py             ToolAuditRepo
app/tools/mcp_client.py        MCP 清单源(async)
app/graph/nodes/agent.py       tools 节点改造 + ticket_confirm 节点 + route_after_tools
app/graph/state.py             pending_write_tool_call 键
app/graph/builder.py           新节点/边
app/graph/prompts.py           意图 few-shot(D16)+ 三条 Agent prompt 的建单规则(D14)
app/services/graph_service.py  toolkit_builder 改 await;中断翻译分派;放弃预览补审计
app/main.py                    async toolkit_builder 装配
app/api/routes_chat.py         无改动(resume 载荷已通用)
app/static/index.html          工单预览卡片
app/db/models.py               ToolAuditLogORM
mcp_servers/logistics_server.py
mcp_servers/after_sales_server.py
scripts/ch08_demo_audit.py     超时/重试/写不重试 的审计演示
```

现有文件去向:`app/tools/ecommerce.py` 的 `query_order`/`query_product` 迁入插件模块(或插件模块 re-export),`query_logistics` 下线(本体保留供 mock 测试);`app/tools/ticketing.py` 保留工厂本体,供插件登记与 `/api/tickets` 共用。

## 7. 测试与验收映射

单测(TDD):
- catalog:三样缺一构造失败、重名规则、插件发现容错。
- 执行引擎:校验拦下(不执行、不重试、审计「校验拦下」)、权限拒绝(写未确认、审计「权限拒绝」、fake 工具零调用)、超时重试计数(验收 6)、写超时 0 重试、暂时性 vs 非暂时性、业务空结果不重试、结果中文不转义、审计失败不影响执行、审计字段齐全。
- ticket_confirm 节点:interrupt 前零 writer、resume 确认执行、取消审计权限拒绝、垃圾 resume 按取消。
- 图:route_after_tools 两分支、确认后回 agent、tools 节点写工具不直接执行、写后未轮到的调用合成 cancelled 回执。
- 意图:pinned few-shot 下「帮我建个工单」→ 订单(标注样例跑一遍,真模型冒烟)。
- MCP:fake client 两 Server 清单合并/来源标注/刷新失败沿用快照/刷新超时。
- 前端卡片:Vibe Coding 手工验收。

集成(真 MySQL):审计落库字段、`tool_audit_logs` DDL 对齐。
数据类验证:`evals/run_tool_eval.py` 的 query_logistics 用例改由 MCP 提供工具(需先起两个 MCP Server),跑通即验收 2 的自动化口径;`Intents` few-shot 用标注样例 + 真模型冒烟验证。

验收映射:
1. 新写简单工具 → 新增 `app/tools/plugins/echo.py` 一个文件,重启服务后对话可调;核心文件零改动。
2. 两 MCP Server 独立进程启动,问物流轨迹 → Agent 经 MCP 查到并回答。
3. Server 侧加工具只重启该 Server → 客服不重启、代码不动,下一轮 Agent 可用。
4. 「帮我建个工单」但信息不全 → 追问补齐 → 预览卡 → 确认 → `tickets` 落一条、回复带工单号。
5. 同流程点取消 → 未建单,审计该 `create_ticket` 状态「权限拒绝」。
6. `scripts/ch08_demo_audit.py`:只读工具超时 → 重试 + 超时状态 + 耗时;写工具超时 → retry_count=0。

## 8. 风险

- **Context7 复核的 SDK 2.x 与 adapters 0.3.1 组合**:`MCPServer` 命名与 client 的 `streamable_http` 是实测过的版本线;若 2.x 的 `mcp.run` 参数与文档有出入,以运行验证为准,不自行换库。
  > **勘误(2026-11-11)**:组合实际钉为 **mcp 1.30 `FastMCP` + adapters 0.3.2**(adapters 无 2.x 支持);`FastMCP` 是 1.x 的正确名字,见 D10 勘误。
- **每轮刷新 MCP 清单**增加每轮 2 次 HTTP(list_tools),本地进程毫秒级;Server 未起时每轮 WARN,可接受。
- **售后路绑工具**是 ch06 裁定的有意修订,可能让售后 Agent 重复查单;prompt 已写「证据/订单数据已预取优先用」,真模型冒烟观察。
- **前端卡片**不套 TDD,靠手工验收;卡片与订单卡片共用暂停态,pausedAi 复用需回归订单卡片。
