# ch02 Function Calling 工具链 设计文档

- 日期:2026-09-12
- 状态:已评审定稿(brainstorm 阶段用户确认)
- 前置:ch01 纯对话链路已交付(SSE 流式对话、结构化提取、内存会话)
- 下一章预告:向量检索 / RAG,faq 表届时退居原始录入(DDL 注释已预留)

## 1. 目标与非目标

### 目标

1. 项目基建:FastAPI + SQLAlchemy 分层骨架;MySQL 由 Docker 起建;四张表(faq / conversations / messages / tickets)按已定稿的 `sql/ch02.sql` DDL 落库并灌测试数据
2. 五个业务工具(LangChain `@tool` 装饰器定义):
   - `query_order` 查订单 / `query_product` 查商品 / `query_logistics` 查物流:真实场景走公司电商与物流系统 API,演示起见工具内部随机生成数据返回,不接真实接口、不建表
   - `query_faq` 查常见问题:SQL LIKE 关键词查 faq 表
   - `create_ticket` 创建人工工单:写入 tickets 表,并将会话状态置「已转人工」
3. 工具基础设施:注册管理、参数 Schema 校验、执行错误处理、超时重试;工具结果回灌给模型组织回答
4. 工具链接入现有客服聊天:用户在 SSE 聊天页问一句 → 后端「模型定工具 → 执行 → 回灌收敛」;最终回答仍逐 token 流式;工具执行阶段先推状态帧;聊天记录(含工具调用申请与结果)落 conversations / messages 表;气泡内显示本轮工具轨迹徽章
5. 单轮调用:模型调一次工具即收敛,不做自动循环

### 非目标(本章不做)

- 多轮自动循环的 Agent Loop(不引入 create_agent / LangGraph 编排)
- 向量检索、RAG(ch03)
- 真实电商系统 / 物流系统 API 接入(工具内 mock)
- 登录体系(前端生成访客 id 即可)
- 多进程/多实例部署(延续 ch01 单进程 uvicorn)

## 2. 技术选型(已定,不换)

| 项 | 选择 | 说明 |
|---|---|---|
| Web 框架 | FastAPI + uvicorn | SSE 机制沿用 ch01(`fastapi.sse.EventSourceResponse`) |
| ORM | SQLAlchemy 2.0 **async** + asyncmy 驱动 | 全链路 async;asyncmy 装不上降级 aiomysql,以实际安装结果为准 |
| 数据库 | MySQL 8.4,Docker 起建,端口映射 **3307:3306** | 3306 已被本机 Windows MySQL 服务占用,共存不互扰 |
| LLM 工具编排 | LangChain 1.x `bind_tools` + `@tool`,**手写单轮编排** | 不用 create_agent/Agent 框架:工具基础设施(注册/校验/超时/重试)是本章要建的东西,不藏进框架 |
| 模型 | 当前 .env:doubao-seed-2-0-mini(火山方舟) | 官方文档确认支持 Function Calling;OpenAI 兼容协议,换上游只动 .env |
| token 计数 | tiktoken cl100k_base 近似 | 沿用 ch01 |
| 包管理 | uv + pyproject.toml | 新增依赖 sqlalchemy>=2.0、asyncmy |

## 3. 架构与目录

```
app/
  core/
    config.py                # + DB 连接配置(db_host/port/user/password/name)、工具超时/重试配置
    llm.py                   # 不动(模型唯一构造处)
  db/
    engine.py                # create_async_engine + async_sessionmaker + get_session 依赖;lifespan ping fail-fast
    models.py                # 四个 ORM(Conversation/Message/Faq/Ticket),严格对齐 sql/ch02.sql
  repositories/              # 一表一仓,只说 SQL 不说业务
    conversations.py         # get_or_create(公共会话键)、set_status
    messages.py              # 批量落消息、按会话取历史;rows ↔ LangChain 消息双向映射(纯函数,可单测)
    faqs.py                  # search_like(keyword) —— SQL LIKE 查询
    tickets.py               # create:工单号 = T + 日期 + 当日序号,主键冲突重试一次
  services/
    session_store.py         # SessionStore 协议方法改 async;InMemorySessionStore 保留(单测用)
    session_store_mysql.py   # MysqlSessionStore:DB 做唯一事实源,组装 conversations/messages 两仓
    chat_service.py          # 改造:单轮工具编排(§5)
    trimmer.py               # 小改:AIMessage(tool_calls) 与其后 ToolMessage 成组裁剪,不裁散
  tools/
    registry.py              # ToolRegistry:注册管理 + execute(tool_call):校验→超时→重试→错误兜底,永不抛出
    ecommerce.py             # query_order / query_product / query_logistics(内部随机生成,不接真实 API)
    knowledge.py             # query_faq(用 faqs 仓)
    ticketing.py             # create_ticket(用 tickets 仓 + conversations 仓)
    mock_data.py             # 三个 mock 工具的假数据生成器
  prompts/chat.py            # system prompt 改写(§8)
  api/routes_chat.py         # + user_id 入参;SSE 协议加 tool 状态帧(§7)
  api/routes_extract.py      # 不动(ch01 遗产)
  static/index.html          # 聊天页改 Vibe Coding:工具徽章、user_id 生成、会话键迁移
sql/ch02.sql                 # DDL 已定稿(用户预制);本章补 INSERT 测试数据段
docker-compose.yml           # MySQL 8.4,3307:3306,sql/ch02.sql 挂 /docker-entrypoint-initdb.d
tests/                       # 单测 + 集成测试(§9)
```

组件边界:

- **ToolRegistry**:`register(tool)` / `execute(tool_call) -> ToolMessage`。execute 永不向编排层抛异常——任何失败(校验、超时、重试耗尽、未知工具名)都兜成错误 JSON 文本的 ToolMessage,由模型向用户致歉;同时产出 `ok` 布尔给 SSE 状态帧。
- **repositories**:只暴露数据语义方法,不懂 LangChain(messages 仓的序列化映射函数除外,那是纯函数)。tickets 仓的工单号来源:当日(按 created_at 日期)最大序号 + 1,主键冲突时整体重试一次。
- **SessionStore 协议(async 化后)**:`get_or_create(cid_hint: str | None, user_id: str) -> str`(解析/创建会话,返回公共会话键)、`get_history(cid) -> list[BaseMessage]`、`append(cid, msgs)`、`exists(cid)`。InMemory 与 Mysql 两实现同签名。
- **MysqlSessionStore**:实现上述协议,服务层只依赖协议。ch01 注释预留的「换数据库只加实现」在本章兑现。
- **tools 层**:工具函数持有自己需要的 repo;mock 三件套不碰 DB。`create_ticket` 工具参数仅 `description`(str,必填)与 `ticket_type`(枚举 售后/投诉/咨询,必填),会话关联由工具内部取当前会话,不进模型参数。

## 4. 数据设计

### 4.1 表结构

DDL 已定稿于 `sql/ch02.sql`(用户预制,不改):faq / conversations / messages / tickets 四表,InnoDB + utf8mb4,messages.tool_calls 为 JSON 列、tool_call_id 对号回灌。

### 4.2 消息序列化映射(LangChain ↔ messages 表)

| LangChain 消息 | role | content | tool_calls(JSON) | tool_call_id |
|---|---|---|---|---|
| HumanMessage | user | 正文 | NULL | NULL |
| AIMessage(纯文本) | assistant | 正文 | NULL | NULL |
| AIMessage(带申请单) | assistant | 可为空 | `[{id,name,args}]` | NULL |
| ToolMessage | tool | 结果文本 | NULL | 对应申请单 id |

反序列化对称还原;映射为纯函数,round-trip 单测覆盖。

### 4.3 会话键与用户标识

- 公共会话键改为 `conversations.id`(DB 自增主键的字符串形式)。页面存的旧 `c-xxx` 解析不出数字 → 视为新会话,meta 返回 DB 真 id,前端本就从 meta 更新,无感迁移;**不存在的数字 id 同样按新会话处理**(auto_increment 无法沿用任意 id,meta 会带新 id 返回)
- `user_id`:页面加载时生成 `guest-xxxx` 存 sessionStorage,随请求携带;缺省值 `guest`(curl 友好)
- 续聊**不做归属校验**:访客无登录,知道会话 id 即续聊,与 ch01「沿用 id」语义一致
- `conversations.status`:create_ticket 成功 → 置「已转人工」

### 4.4 测试数据(faq 表)

- 灌 ≥8 条,覆盖退货政策、发货时效、发票、换货等类目(验收 2 靠「退货政策」命中)
- **刻意不含**「邮费」「运费」相关条目——验收 3 的漏召回是预期结果,且写入集成测试断言(0 命中)
- INSERT 段补进 `sql/ch02.sql` 文件尾

### 4.5 Docker 与初始化

```yaml
services:
  mysql:
    image: mysql:8.4
    ports: ["3307:3306"]
    environment: MYSQL_ROOT_PASSWORD / MYSQL_DATABASE=ai_customer_service
    volumes:
      - ./sql/ch02.sql:/docker-entrypoint-initdb.d/01-ch02.sql
      - mysql_data:/var/lib/mysql
```

注意:`/docker-entrypoint-initdb.d` 只在数据卷首次初始化时执行,后续改 sql 文件需 `docker compose down -v` 重建数据卷(dev-notes 记坑)。

## 5. 数据流(单轮编排)

```
用户消息(+ user_id)
  → store.get_or_create(建/取 conversations 行)
  → DB 读历史(反序列化)→ trimmer 配对裁剪
  ↓
第一次调用:llm.bind_tools(tools).astream(消息)      ← 流式,边攒 AIMessageChunk 边发 delta
  ↓ 无 tool_calls                     ↓ 有 tool_calls
正常收流结束(体验同 ch01)             对每个 tool_call:
                                        ① SSE 推 {"type":"tool","name":…,"status":"running"}
                                        ② registry.execute(tool_call) → ToolMessage(失败也是文本,不中断)
                                        ③ SSE 推 {"type":"tool","name":…,"status":"done","ok":true/false}
                                      全部执行完 → 第二次调用:llm.astream(messages)   ← 不绑工具,物理强制收敛,流式出最终回答
  ↓
finally:本轮产生的消息序列一次性落库
  [Human, AIMessage(tool_calls)?, ToolMessage+, AIMessage(最终/部分)]
```

关键取舍:

1. **两次调用都流式**:第一次 bind_tools 流式攒 chunk;无工具路径与 ch01 逐 token 体验完全一致,不退化成整段蹦出
2. **running 状态帧的时机**:第一次调用收流完毕、开始执行该工具前推送(不用流中途的 tool_call_chunks 提前推——参数未攒完,时机也不确定);一条 tool 帧 = 一次执行,严格 running → done 成对
3. **第二次调用不绑工具**:单轮语义的保证——模型想再调也没得调,无需循环计数器
4. **无工具路径的消息流**:Human + AIMessage,与 ch01 相同;工具路径完整保留申请单与结果四件套
5. mock 工具内部 0.2–0.6s 随机延迟:模拟真实 API 延迟,让状态帧肉眼可见

## 6. 错误处理

| 故障点 | 处理 |
|---|---|
| 模型传参不合法 | `@tool` pydantic schema 校验拦下,registry 兜成 `{"error":"invalid_args","detail":…}` 文本回灌,模型据此致歉;SSE tool 帧 `ok:false` |
| 工具执行异常/超时 | 单工具 5s 超时(可配),失败重试 2 次(固定 0.3s 间隔),仍败 → `{"error":"tool_failed"}` 文本回灌,**永不向编排层抛出**,对话不中断 |
| 工具名不存在(模型幻觉) | 同上兜底 + warning 日志 |
| DB 连不通 | 启动 lifespan ping `SELECT 1`,失败进程即退(fail-fast,同 ch01 .env 风格) |
| 流中途落库失败 | 沿用 ch01 机制:finally 中 append 抛出 → 路由捕获 → SSE error 事件;回复已上屏、仅持久化丢失,demo 可接受,dev-notes 记录在案 |
| 上游模型失败 | 502(建连/首事件)/ error 事件(中途),机制原样沿用;第二次调用的失败同样走 error 事件 |

## 7. SSE 协议(ch01 协议的增量)

| 事件 | 载荷 | 说明 |
|---|---|---|
| meta | `{conversation_id, model}` | conversation_id 语义变为 DB 数字串 id |
| delta | `{content}` | 不变;工具路径下最终回答的 delta 出现在 tool 帧之后 |
| **tool(新)** | `{name, status:"running"\|"done", ok?:bool}` | 工具状态帧;done 时带执行成败 |
| done | — | 不变 |
| error | `{message}` | 不变 |

## 8. Prompt 改写(app/prompts/chat.py)

- 删除旧约束 1「你无法查询实时订单、物流、库存数据」——已不成立
- 新增工具使用规则:订单/物流/商品的具体进度必须先调对应查询工具,以工具返回数据作答,**严禁编造**;售后政策类问题先 `query_faq`,查无结果时按一般规则回答并声明仅供参考;用户明确要求人工、或超出能力范围 → `create_ticket`
- 语气与安抚规则沿用

## 9. 测试策略

TDD 主线(不碰 DB 的单测,红→绿逐任务):

1. 消息序列化映射(纯函数):四类消息 round-trip 等价
2. trimmer:assistant(tool_calls)+ToolMessage 成组裁剪,预算装不下整组丢;保底 2 条组感知——若保底区内落入某组的 ToolMessage,连带其配对 AIMessage 一起保留,任何情况下不产生孤儿 ToolMessage
3. ToolRegistry 六路径:成功 / 校验失败 / 异常重试后成功 / 重试耗尽 / 超时 / 未知工具名;断言「永不抛出、总产 ToolMessage」
4. mock 工具:随机但结构固定(断字段)
5. 编排:扩展 ScriptedChatModel 支持按次序返回「带 tool_calls 的 AIMessage → 文本」;断言单轮收敛(第二次调用不带 tools)、事件顺序 delta→tool→delta、finally 落库序列完整(InMemory store 断言)
6. SSE 路由:tool 帧先于最终 delta、user_id 透传、meta 返回 DB 真 id

集成测试(真 MySQL,pytest 标 `integration`,连不上自动 skip):

- MysqlSessionStore:get_or_create、含 tool 消息落库读回、换新 engine 再读(重启语义)
- faqs 仓:「退货政策」LIKE 命中;「邮费」断言 0 命中(验收 3 写进测试,漏召回是预期)
- tickets 仓:建单、工单号格式 `T+日期+序号`、当日序号递增、conversation 状态联动「已转人工」

数据/Prompt 类产出(faq INSERT、system prompt)按工作要求以标注问法跑真实链路验证,不硬套 TDD。聊天页走 Vibe Coding,不套流程。`integration` marker 在 pyproject.toml 的 `markers` 配置中注册。

## 10. 验收标准

1. 浏览器打开聊天页,问「订单 1001 的物流到哪了」:气泡带工具徽章,模型按 query_logistics 返回结果作答
2. 问「退货政策是什么」:query_faq LIKE 查得并作答
3. 换说法问「邮费是多少」:关键词查表 0 命中——**漏召回是预期结果**,记录进 dev-notes/ch02.md,留给下一步(向量检索)升级

## 11. 交付物

- 演示命令(docker compose up、uvicorn 启动、curl 最小验收、浏览器路径)
- 测试结果(单测全绿 + 集成测试真 MySQL 通过)
- `dev-notes/ch02.md` 开篇追记,此后每阶段追记(brainstorm 定稿、计划评审、每任务完成、code review、finish)
