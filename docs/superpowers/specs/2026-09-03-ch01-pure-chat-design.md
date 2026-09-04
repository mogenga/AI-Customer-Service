# ch01 纯对话链路 设计文档

- 日期:2026-09-03
- 状态:已评审定稿(brainstorm 阶段用户确认)
- 下一章预告:数据库会话持久化、工具调用、RAG(本设计预留接口,不做实现)

## 1. 目标与非目标

### 目标

1. 多轮对话接口,SSE 流式输出,逐 token 推送
2. Prompt 模板化管理(LangChain PromptTemplate),System Prompt 写明电商客服角色设定与行为约束
3. 售后描述结构化提取(`with_structured_output`),字段:订单号、诉求类型、期望方案
4. 多轮上下文最简版:服务端持有历史,token 预算裁剪

### 非目标(本章不做)

- 工具调用、Agent 循环
- 数据库持久化(内存会话,后续章节换库,只动 `SessionStore` 实现层)
- 前端聊天页面(本章验收全部用 curl)
- 多进程/多实例部署(单进程 uvicorn)

## 2. 技术选型(已定,不换)

| 项 | 选择 | 说明 |
|---|---|---|
| Web 框架 | FastAPI + uvicorn | SSE 用 `StreamingResponse` |
| LLM 编排 | LangChain(LCEL) | `ChatPromptTemplate | llm | StrOutputParser` |
| 模型接入 | `langchain_openai.ChatOpenAI` | OpenAI 兼容协议直连上游 |
| 候选上游 | DeepSeek / 阿里 DashScope(Qwen)/ 火山方舟(豆包) | 均有 OpenAI 兼容端点,GPT/Claude/Ollama 亦兼容 |
| 配置 | pydantic-settings + .env | |
| token 计数 | tiktoken(cl100k_base) | 非 OpenAI 模型为近似计数,做预算控制足够 |
| 包管理 | uv + pyproject.toml | Python ≥ 3.11 |

## 3. 架构与目录

```
app/
  main.py                   # FastAPI 装配,启动时 fail-fast 校验配置
  api/routes_chat.py        # POST /api/chat(SSE)
  api/routes_extract.py     # POST /api/extract、GET /api/health
  core/config.py            # Settings(pydantic-settings)
  core/llm.py               # get_chat_model() 模型工厂
  services/session_store.py # SessionStore 协议 + InMemorySessionStore
  services/trimmer.py       # token 预算裁剪(纯函数)
  services/chat_service.py  # 对话链组装与流式编排
  services/extraction_service.py  # 结构化提取链
  prompts/chat.py           # 客服 System Prompt 模板常量
  prompts/extraction.py     # 提取 Prompt 模板常量
evals/
  extract_cases.jsonl       # 标注样例集
  run_extract_eval.py       # 真模型跑分脚本
tests/                      # pytest 单测
```

组件边界:

- **SessionStore**(协议):`get_history(cid) -> list[BaseMessage]`、`append(cid, [msgs])`、`exists(cid)`。内存实现为 `dict[str, list[BaseMessage]]` + `threading.Lock`。换数据库时新增实现类,服务层不改。
- **trimmer**(纯函数):`trim_history(messages, budget, keep_system=True) -> list[BaseMessage]`。规则见 §5。
- **chat_service**:只负责「取历史 → 裁剪 → 组 prompt → 流式 → 回写历史」编排。
- **core/llm**:唯一构造模型实例的地方,读 Settings;所有服务共用同一工厂。

## 4. API 契约

### 4.1 POST /api/chat(对话,SSE)

请求:

```json
{ "conversation_id": "可选;缺省则新建", "message": "用户消息,非空" }
```

响应 `Content-Type: text/event-stream`,事件流(自定义协议,不用 OpenAI 的 `[DONE]` 哨兵):

```
data: {"type":"meta","conversation_id":"c-<uuid4hex12>","model":"deepseek-chat"}

data: {"type":"delta","content":"您"}

data: {"type":"delta","content":"好"}

data: {"type":"done"}
```

失败时在已推送 delta 之后追加 `data: {"type":"error","message":"..."}` 并正常结束流。

会话语义:未传 `conversation_id` → 新建会话并在 meta 事件回传新 id;传了不存在的 id → **视为新会话,沿用该 id 直接开始**(不 404,客服场景下客户端重试成本最低)。

### 4.2 POST /api/extract(结构化提取,同步)

请求:`{ "text": "售后描述,非空" }`

响应 200:

```json
{
  "order_id": "2026081500123 或 null",
  "issue_type": "退款|退货退款|换货|维修|物流问题|发票|其他",
  "expected_solution": "用户期望的处理方式原文概括,或 null"
}
```

`issue_type` 为中文枚举值(对国内电商业务直读友好);`order_id` 未提及 → `null`。

### 4.3 GET /api/health

返回 `{"status":"ok","model":"<当前模型名>"}`,用于启动确认。

### 4.4 校验与状态码

- `message` / `text` 为空串或缺失 → Pydantic 校验 422
- **上游不可达的 502 机制(对话接口)**:SSE 的 `StreamingResponse` 一旦返回,状态码即已提交,事后无法改 502。因此路由内先打开上游流并 await 第一个 chunk,拿到后再构造 `StreamingResponse` 回放首 chunk 并继续;若建连/首 chunk 阶段失败 → HTTP 502,`{"detail":"上游模型不可用:..."}`。流已开始后的中途错误 → `error` 事件(状态码无法再变)。
- **提取接口的解析失败**:`with_structured_output` 返回无法解析/枚举非法(上游不支持或输出跑飞)→ HTTP 502,`{"detail":"结构化输出解析失败:..."}`

## 5. 核心行为设计

### 5.1 多轮上下文与裁剪

- 服务端按 `conversation_id` 持有 `list[BaseMessage]`(HumanMessage / AIMessage)。
- 每轮:取全量历史 → `trim_history` 裁剪 → 拼 prompt → 流式 → 流结束后把「本轮用户消息 + 完整 AI 回复」一次性 `append` 回 store。
- **裁剪规则**:system prompt 不占预算、始终保留;对「历史 + 本轮输入」从最新往最旧累计 tiktoken(cl100k_base)token 数,装满 `HISTORY_TOKEN_BUDGET`(默认 3000)为止,装不下的旧消息**整条**丢弃;保底至少保留最近 2 条(计数不含 system,仅指历史/输入消息)。已知限制:所有 system 消息会被归拢到输出开头——若未来出现对话中段插入的 system 消息,其原顺序不保(本章单一前置 system prompt,不受影响)。
- 客户端中途断开:`finally` 中把已流出的部分回复连同用户消息落历史,保证上下文连续。

### 5.2 Prompt 设计

- `prompts/chat.py`:客服角色设定(身份、语气、能力边界、不编造订单信息、遇到无法处理引导转人工),经 `ChatPromptTemplate.from_messages([("system", ...), MessagesPlaceholder("history"), ("human", "{input}")])` 模板化。
- `prompts/extraction.py`:提取指令 + 字段定义 + 少量 few-shot 示例,输出经 `with_structured_output(AfterSalesExtraction)` 约束。

### 5.3 结构化输出 Schema

```python
class IssueType(str, Enum):
    REFUND = "退款"
    RETURN_REFUND = "退货退款"
    EXCHANGE = "换货"
    REPAIR = "维修"
    LOGISTICS = "物流问题"
    INVOICE = "发票"
    OTHER = "其他"

class AfterSalesExtraction(BaseModel):
    order_id: str | None          # 未提及 → None
    issue_type: IssueType
    expected_solution: str | None
```

提取链使用 `temperature=0`;对话链默认 `temperature=0.7`(可配)。依赖上游 function calling 能力;DeepSeek/DashScope/Ark 均支持。**风险**:Ollama 下部分开源模型对结构化输出支持不稳,届时降级 `method="json_mode"` 或提示用户换模型,不在本章扩大处理。

## 6. 配置(.env)

```ini
# ── 当前生效三件套(切厂商只改这三行)──
LLM_BASE_URL=https://api.deepseek.com
LLM_API_KEY=sk-xxx
LLM_MODEL=deepseek-chat

# ── 预置(注释切换)──
# 阿里 DashScope(Qwen): https://dashscope.aliyuncs.com/compatible-mode/v1  模型: qwen-plus
# 火山方舟(豆包):     https://ark.cn-beijing.volces.com/api/v3             模型: <接入点ID或模型名>
# OpenAI:              https://api.openai.com/v1                           模型: gpt-4o-mini
# Ollama 本地:          http://localhost:11434/v1                           模型: qwen2.5:7b

HISTORY_TOKEN_BUDGET=3000
LLM_TEMPERATURE=0.7
```

配置缺失/非法 → 启动 fail-fast,报错指明缺哪个变量。

## 7. 测试策略

### 7.1 单测(TDD,红→绿→重构)

| 对象 | 关键用例 |
|---|---|
| trimmer | 超预算丢最旧;system 始终保留;预算内全保留;空历史;保底保留最近 2 条 |
| InMemorySessionStore | append/get 往返;不存在的 cid 返回空;多会话隔离 |
| chat_service(注入 Fake 流式模型) | delta 序列完整;流后历史正确落「用户+完整回复」;新建会话返回 cid |
| SSE 路由(httpx + Fake 模型) | 事件序列 meta→delta*→done;422 空消息;中途异常发 error 事件 |
| extract 路由(Fake 结构化模型) | 正常 JSON;422 空文本 |

Fake 模型用 `langchain_core.language_models.fake_chat_models.GenericFakeChatModel`(支持流式)与依赖注入覆盖。

### 7.2 标注样例评估(替代纯 Prompt 的单测)

- `evals/extract_cases.jsonl`:15 条真实感中文售后描述 + 期望字段(覆盖:含单号/不含单号、七类诉求各至少 1 条、口语化表达、期望方案显式/隐式)。
- `run_extract_eval.py`:直连真模型逐条提取,按字段统计正确率并输出明细表。
- **验收线:单字段正确率 ≥ 90%,且无 `issue_type` 枚举外的非法值。**

### 7.3 人工验收(对应三条验收标准)

1. `curl -N POST /api/chat` 可见逐 token 流式输出
2. 同一 `conversation_id` 两轮:第一轮「帮我查订单 2025081200341 到哪了」,第二轮「我上一条消息里提到的订单号是多少?直接把数字打出来」(强制回忆问法,确定性验证上下文注入;自然语言追问在 temperature 0.7 下非确定性,不作判据),第二轮回复须包含第一轮单号
3. `curl POST /api/extract` 发售后描述,返回符合 §4.2 的 JSON

## 8. 风险与对策

| 风险 | 对策 |
|---|---|
| 三家上游 API 行为差异(如流式 chunk 粒度、usage 字段) | 只依赖 OpenAI 兼容协议的公共子集;验收真调三家中至少一家 |
| tiktoken 对中文/非 OpenAI 模型计数偏差 | 仅用于预算裁剪,允许 ±10% 级误差;预算可配 |
| `with_structured_output` 各上游实现差异 | 真模型跑标注集验证;失败降级 json_mode |
| LangChain 版本迭代快,API 与记忆不符 | 实现前一律先查 Context7 最新文档,不凭记忆写 |

## 9. 过程留痕

`dev-notes/ch01.md` 随阶段追记:brainstorm 定稿、计划评审、每任务完成、code review 结论、finish;每段记录用户关键原话、产出路径、拒绝/纠偏、翻车与返工。
