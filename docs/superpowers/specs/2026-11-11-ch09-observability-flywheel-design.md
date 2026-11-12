# ch09 可观测性与数据飞轮(Langfuse + 置信度闸 + 待审队列 + 评估趋势)· 设计文档

> 2026-11-11 · brainstorm 定稿待批。上游需求:用户需求书(6 项功能需求 + 技术栈 + 本章不做 + 验收 6 条 + 工作要求 5 条),`sql/ch09.sql` 已给出 `review_queue` / `eval_runs` DDL 与 `low_confidence_questions` 两个新列。
> 结构沿用前八章 spec:目标 / 方案取舍 / 决策记录 / 架构与数据流 / 各面契约 / 模块布局 / 测试与验收映射 / 风险。

## 1. 目标与非目标

**目标**——给客服系统装上眼睛,再把答不上的问题变成改进燃料:

1. **全链路可观测**:自部署 Langfuse;LangGraph 编译时挂一次 Langfuse `CallbackHandler`;每条请求在界面上能展开完整 trace 树(节点 span、LLM prompt 与输出、工具调用与结果、检索证据、token 与耗时)。
2. **成本归因**:意图识别的结果写进 trace 标签/元数据,按意图维度汇总 token 与成本。
3. **飞轮入口统一**:检索置信低、自检拒答、用户 👎 三个入口全部落 `low_confidence_questions`,各带 source;落池时快照当轮召回片段(Top 5 原文 + 分数)进 `retrieved_chunks`;👎 从会话 checkpoint 尽力回捞,没走检索则空。
4. **正式置信度检查**:把 ch05 的「证据非空即过」升级为 `evidence_confidence`(精排 Top1、有效证据数、Top1-Top2 分差),阈值用 ch04 评估集校准;闸的位置不变(检索之后、进 Agent 之前),拦下 → 兜底话术 + 落池。
5. **飞轮流水线**:标准化(FAQ 式问题 + 示例答案)→ 模型查重(与待审队列比对,命中累加 `occurrence_count`,否则新建)→ 人工审核(通过 = 走 ch03 落库 + 向量化写入知识库;驳回 = 关单);归并落点写回 `matched_review_id`。
6. **评估趋势**:复用 ch04 评估集与指标(Recall@K、MRR、Faithfulness),定期跑,每轮写 `eval_runs`,页面上按时间连成趋势,下滑一眼可见。
7. **前端**:`/review` 后台页——待审队列(标准化问题、出现次数、示例答案,点开看用户原话 + 召回片段,通过/驳回)+ 评估趋势 + 意图成本表。

**非目标**(本章不做):
- 低置信度问题按主题归类的微调分类器(下一步);
- Langfuse 的告警、评分回写、数据集实验;评估趋势不替代 ch04 的四策略对比报告;
- 多租户 / 鉴权(课程形态);
- 已通过审核的问题再次落池的「检索漏检」归因(只记新缺口,不追已有知识为何没检到)。

## 2. 方案取舍

**取舍一:意图成本怎么落(用户拍板 甲;实现细节按同仓库参考教程实现实测结论修正,见 D6)**

- **甲(选定)**：意图判定后，用 `propagate_attributes(tags=["intent:<意图>"], metadata={...})` 包住一个零成本 `create_event` 观测，把 trace 级 tags/metadata 打上；成本查询按 (tags, traceId) 拉 observations 明细聚合。同仓库参考教程实现已实测跑通，前提是回调 `run_inline=True`（否则标签静默丢失）。
  代价：意图识别自己那次调用也计在该轮 trace 内（语义一致，不是缺陷）；aggregations 依赖 trace 级 tags 正确落到 observation 行，靠 D7 的明细聚合规避版本差异。
- **乙**：只补一个 tagging observation 但不加 `run_inline`。看起来更省事，但同仓库参考教程实现实测：默认回调在独立 task 里跑，OTel context 对不上，标签静默丢失；而且「零成本标签行」本身不携带成本，必须走明细聚合才有意义。
- **丙**：服务层自开 trace 根 span、意图出来再改根。v4 观测不可变，改不动已产生的 generation，否决。

**取舍二:评估趋势放哪(用户拍板 甲)**

- **甲(选定)**:并入 `/review` 后台页(上:待审队列;下:评估趋势 + 意图成本)。审核与看趋势是同一条飞轮的两头,少一个页面。
- **乙**:独立 `/eval-trend` 页,多一个入口。
- **丙**:塞进 `/rag-eval`,语义是 ch04 四策略报告,混淆,否决。

**取舍三:标准化与查重一次还是两次 LLM(用户拍板 乙)**

- **甲**:一次调用输出 `{标准问题, 示例答案, duplicate_of}`,省一次外呼但单 prompt 两件事,标注验证无法归因。
- **乙(选定)**:拆两次——先标准化,再拿标准化结果查重。各用各的标注样例验证,失败点清晰;多一次后台往返,用户无感知。
- 说明:同仓库参考教程实现(`example/python/app/core/flywheel.py`)用的是甲(一次调用、结构化输出),两者都可行;本仓库按用户拍板走乙,查重语义(候选范围/驳回终审)则采用参考教程实现已定稿的规则(见 D14)。

## 3. 决策记录

**D1 Langfuse 部署形态:独立 compose 文件,镜像走国内镜像站**
新增根目录 `docker-compose.langfuse.yml`,包含 `langfuse-web`(宿主 3000)、`langfuse-worker`、`postgres:16`、`clickhouse/clickhouse-server`、`redis:7`、`minio`。只有 web 映射到宿主,其余只走容器网络(宿主 5432/6379 已被占用)。所有镜像加 `docker.m.daocloud.io/` 前缀(本机直连 Docker Hub 不通,已实测该镜像站可拉 `langfuse/langfuse:4`);文件头注释写清如何换回官方源。不并入现有 `docker-compose.yml`,避免把 MySQL/Milvus 栈拖进 Langfuse 依赖。
用 `LANGFUSE_INIT_*` 无头初始化(`org/project/email/password/public_key/secret_key`)首次启动即建好项目与固定密钥,`.env.example` 直接给同一组 `pk-lf-... / sk-lf-...`,免手工注册。

**D2 SDK 与服务器版本:Python SDK 5.x + 服务端 `langfuse/langfuse:4`(当前 4.78)**
官方兼容矩阵:Python SDK v5 要求自部署 v4.59.0+,4.78 满足;SDK v5 只用我们需要的能力(`langfuse.langchain.CallbackHandler`、`propagate_attributes`、`get_client`、`flush/shutdown`、`api.metrics`)。锁定 `langfuse>=5.2,<6`。
同仓库参考教程实现(`example/python`,已实测跑通 ch09)用的是 **server 3.218 + SDK 4.14**,并踩到两个真实坑,本设计直接继承结论:D6 的 `run_inline=True` 与「标签写成 event 观测」、D7 的「按 (tags, traceId) 拉明细再客户端聚合」。版本差异(3→4、4→5)只影响 metrics 端点选择:`api.metrics.metrics`(v2,server v4 有)优先,若实测 4xx 则回落 `api.legacy.metrics_v1.metrics`(同仓库参考教程实现实测可用)。不因此改动技术选型;真出现 5.x 独有 API 漂移,回退 `>=4.18,<5` 是一行改动(上述接口 v4 均有)——写进风险。

**D3 回调只挂一次:编译后 `with_config`**
`build_graph` 返回 `builder.compile(checkpointer=...)`,生产装配在编译产物上 `.with_config({"callbacks": [handler]})` 一次。LangGraph `Pregel.with_config` 返回同类副本,后续 `astream` 内部 `merge_configs(self.config, config)` 会把每轮 config 与它合并,`aget_state` / checkpointer 全部保留。不逐轮往 config 塞回调。无密钥(单测/未配置)时完全不构造 handler,图行为不变。

**D4 客户端单例与关闭**
生产装配(`create_app` 的引擎分支)按 `Settings.langfuse_*` 显式构造 `Langfuse(public_key, secret_key, base_url)`(不依赖 SDK 读 OS env——我们的配置在 `.env`,pydantic 不会导出到 `os.environ`),随后 handler 经 `get_client()` 复用该单例。handler 是 D6 的 `run_inline=True` 子类。lifespan 收尾 `flush()` + `shutdown()`;异常吞掉只 WARN(可观测是旁路,不能拦住关停)。

**D5 trace 名称与会话关联**
`GraphChatService._config()` 增加 `run_name="chat-turn"` 与 `metadata={"langfuse_session_id": conversation_id}`(handler 只在根 run 解析 `langfuse_session_id`,这正是每轮图调用的位置)。Langfuse 里同一会话的多轮可按 session 串起;订单卡片/工单预览的 resume 由 handler 原生按 `thread_id` 复用上一轮 trace(源码已核:`_PendingResumeTraceContextStore`),不额外处理。handler 实例在编译时挂一次、逐轮复用:根 run 结束时 handler 会 `_reset` 自己的 run 映射(源码 `finally` 分支),不会随轮次无限增长;`chat-turn` 的 run_name 让每轮在 Langfuse 里各成一条 trace。

**D6 意图标签:回调走 `run_inline=True`,标签写成零成本 event 观测**
同仓库参考教程实现(`example/python/app/core/observability.py`)实测踩坑并已跑通,本设计照搬结论:

1. **`CallbackHandler` 必须子类化 `run_inline = True`**。默认 `run_inline=False` 时 LangChain 把回调丢进独立 executor task,OTel context 挂在别的 task 上;节点里 `propagate_attributes` 写不到当前 trace,标签静默丢失(看起来完全正确的代码)。代价:回调在聊天请求协程内联执行,每次 run 的收尾会占一点流式路径时间;Langfuse 上报是批量异步,实测可接受。
2. **标签用「新建一个 event 观测」落地**,而不是只 `with propagate_attributes(...): pass`——LangGraph 异步调度下当前 span 可能已 ended,OTel 对 ended span 的写入静默丢弃。参考教程实现形状:

```python
with propagate_attributes(
        metadata={"intent": intent, "intent_confidence": f"{confidence:.2f}"},
        tags=[f"intent:{intent}"]):
    get_client().create_event(name="intent-tagged")
```

调用点:`classify_intent` 节点产出意图后立即打一次(参考教程实现同位置),而不是包裹后续 LLM 调用。`intent` 为空时不打。整个函数 try/except 吞掉只 WARN——观测失败不许影响业务流。`create_event` 是零成本观测,trace 级 tags 由 Langfuse 聚合,observations 视图按 (tags, traceId) 拉明细时即可归到意图(D7)。
**为什么不用 config metadata**:`langfuse_tags` 只在根 run 生效,而意图在第三站才可知;v4 观测不可变,事后补标签无法影响已产生的 generation。
**成本口径的边界**:意图标签落在 trace 级(event 观测所在 trace = 当轮图调用的 trace),按 (tags, traceId) 聚合即得该轮全部 observation 的 token;意图识别自身那次小模型调用也计在当轮 trace 内,与「按意图分堆」的语义一致。

**D7 意图成本查询:observations 视图按 (tags, traceId) 拉明细,客户端聚合**
同仓库参考教程实现(`example/python/scripts/cost_by_intent.py`)已实测:自部署 Langfuse 上直接按 `tags` 分组的行为依版本而异,最稳的路径是**拉明细再聚合**——

```python
client.api.metrics.metrics(query=json.dumps({
    "view": "observations",
    "metrics": [{"measure": "totalTokens", "aggregation": "sum"}],
    "dimensions": [{"field": "tags"}, {"field": "traceId"}],
    "filters": [],
    "fromTimestamp": frm, "toTimestamp": to,
}))
```

返回一行 ≈ 一条 trace 在某 tag 下的用量;服务端按 `intent:` 前缀把 tags 归到意图、按 traceId 去重计请求数、token 求和。`fromTimestamp/toTimestamp` 必填(ISO 8601)。端点优先级:`api.metrics.metrics`(v2)→ 4xx 时回落 `api.legacy.metrics_v1.metrics`(同仓库参考教程实现实测可用)。`GET /api/review/intent-cost?days=7` 走同一段聚合代码;`scripts/langfuse_intent_cost.py` 是命令行取证入口(验收 5)。Langfuse 未配置/不可达 → 503。
**关于成本列**:验收口径是「按意图汇总的 token 花销」;`totalCost` 依赖 Langfuse 里为该自定义模型配置单价(`hy3` 无内置价),未配置时恒 0/NULL。因此接口与页面**以 token 为主指标**,另带 `totalCost` 原样透出并在单价未配置时显示「未配置单价」;部署 runbook 里给一句可选操作(在 Langfuse 模型定义里配单价),不把它做成验收前提,也不在应用侧自算价格。

**D8 证据快照:统一构造器,Top 5,只存审核要看的字段**
新增纯函数 `snapshot_evidence(items, limit=5)`:取 `n` 最小的 5 条,每条保留 `{n, chunk_id, section_path, question, answer, score}`,其余丢弃。三个入口共用:
- 检索闸(工具内低分/零召回):用 `_format_results` 前的 `ranked` + `row_by_id` 构造;零召回 → `[]`;
- 图级置信闸拦截:用 `state["evidence"]`;
- 自检拒答:用 `state["evidence"]`;
- 👎:见 D11。
落库为 JSON 列,空列表存 `NULL`(与「那一轮没走检索」语义一致)。

**D9 落池通道扩展:`retrieved_chunks` 关键字参数**
`LowConfSink` Protocol、`make_low_conf_sink`、`LowConfidenceRepo.insert` 增加 keyword-only `retrieved_chunks: list[dict] | None = None`;`LowConfidenceQuestionORM` 增加 `retrieved_chunks`(JSON, `none_as_null=True`)与 `matched_review_id`(BIGINT, FK 语义对齐 DDL,ORM 侧不强绑 relationship)。既有调用点(query_faq / after_sales_retrieve / agent 自检)全部补传快照;新调用点(图级闸、👎)同样。sink 增加可选构造参数 `on_new: Callable[[int], None] | None`——插入成功后回调行 id(缺省 None = 不触发,单测形态)。

**D10 图级置信闸:纯函数 + 落池,位置不动**
新纯函数 `app/services/evidence_confidence.py::compute_evidence_confidence(evidence) -> (float, dict)`:

```text
s1, s2 = Top1/Top2 精排分数(不足补 0)
n_eff  = 分数 ≥ VALID_SCORE_FLOOR 的证据条数(VALID_SCORE_FLOOR = 0.3,「有效证据」线,设计常量)
margin = clip01(s1 - s2)                     # 绝对分差,断崖式领先 vs 一堆似是而非
confidence = 0.5*clip01(s1) + 0.25*min(n_eff/3, 1) + 0.25*margin
```

三个信号都来自检索/精排结果,零额外模型调用;权重是模块常量不进 Settings(校准的是阈值,不是权重)。`VALID_SCORE_FLOOR=0.3` 与同仓库参考教程实现实测值一致;若首轮分布明显不合适,记录后作为设计变更提出。

返回的 dict 是逐项信号(用于日志、trace 元数据与审核页展示)。`_GATE_WEIGHTS`/`n_eff` 上限为设计常量,唯一需要校准的是**阈值** τ(`evidence_confidence_threshold`)。

校准脚本 `evals/_calibrate_evidence_confidence.py` 的取样口径(决定 τ 是否有意义):**必须校准在图级闸真正看到的人群上**。生产路径里,`query_faq` 工具闸已先拦掉零召回与 top1 < `rerank_refusal_threshold` 的问题(这些根本不会进到图级闸),所以脚本:
1. 绕过工具闸,直接调检索器拿原始 reranked 证据;
2. 先模拟工具闸:`top1 < rerank_refusal_threshold` 的题记为「工具闸已拦」,不计入图级闸的样本;
3. 只在「工具闸放行」的子集上计算 evidence_confidence,分别统计 A/B/C/E(应放行)与 D_oob(应拦)的分布;
4. 扫描 τ ∈ [0.05, 0.95] 取 Youden J(可答通过率 − 应拒放行率)最大点,同时输出两桶的误放/误拒数与**被工具闸提前拦掉的可答题数**(那是既有闸的代价,单列报告,不算在图级闸头上)。
产物 `data/evidence_confidence_calibration.json`(分布 + 扫描 + 推荐 τ + 工具闸拦截数),推荐值回填 `Settings` 默认值与 `.env.example`。验收目标:D_oob 误放 ≤ 1/10(**分母是工具闸放行后的 D_oob 题**),可答误拒 ≤ 1/50(**分母是工具闸放行后的可答题**);达不到时脚本原样输出数字并在 dev-notes 记录,由用户裁定,不悄悄调目标。

`confidence_gate` 节点升级为 `(state, config)`:
- `evidence` 为空:维持现状(evidence_ok=False;`evidence_pooled` 沿用检索节点从工具 hint 解析的结果,不重复落池——工具内已落);
- `evidence` 非空且 confidence ≥ τ:放行(`evidence_ok=True`);
- `evidence` 非空且 confidence < τ:调 sink 落池(`reason` 写 `evidence_confidence=x < τ` + 信号明细,source=`retrieval_low_conf`,`original_question` 用用户原话),`evidence_ok=False`、`evidence_pooled=True`,回兜底话术。
`sources` 事件仍在检索节点发(拦截轮用户看到的是兜底话术,角标不会被引用);state 新增 `evidence_confidence: float | None`(服务层每轮显式给 None,共 25 键)。

**D11 👎 接后端:新端点 + checkpoint 回捞**
`POST /api/feedback` body `{conversation_id: str, question: str}`:
1. 用 `graph.aget_state({"configurable": {"thread_id": cid}})` 取最新快照;
2. 若 `snapshot.values["user_message"]` 与 `question`(去空白后)相等,则 `retrieved_chunks = snapshot_evidence(snapshot.values.get("evidence"))`,否则空(NULL);checkpoint 不存在/已换轮/进程重启 → 空;
3. 写 `low_confidence_questions`:source=`user_feedback`,raw_question=question,original_question=question,conversation_id(数字串转 int,其余 NULL)。
4. 成功返回 `{ok: true, pooled: true}`;DB 不可用 → 503。
前端 👎 点击:`POST`(best-effort,失败在气泡里提示「反馈提交失败」),成功文案「已反馈,我们会补充知识」。👍 仍纯前端。
**为什么是服务端回捞不是前端带上证据**:需求写明「从该会话当轮的检索结果里回捞」;checkpoint 是当轮事实源,服务端回捞不信任客户端载荷。代价是 InMemorySaver 重启/旧轮次捞不到——这正是「尽力」的边界,写进文档与页面提示。

**D12 飞轮触发:落池即触发 + 作业兜底(用户拍板 A)**
新增 `app/services/flywheel.py::FlywheelProcessor`(单例):
- `on_new(row_id)`:无事件循环/未启用时 no-op;`asyncio.create_task(self.process_one(row_id))`,任务集强引用防 GC;实例内 `asyncio.Lock` 单飞,防并发叠跑。
- `process_one(row_id)`:读行 → 标准化 → 查重 → 写 `review_queue` / 累加 → 回写 `matched_review_id`;任一步失败 WARN,行保持 NULL 由作业重试。
- `process_pending(limit=20)`:扫 `matched_review_id IS NULL` 的行,按 id 升序逐条 `process_one`。**没有第三列记「已处理」**,失败行会一直留在 NULL——用进程内 `attempts: dict[int, int]` 计数,连续失败 3 次进入跳过名单并 ERROR(重启清零;课程规模可接受,写进风险)。
`make_low_conf_sink` 的 `on_new` 在 `main` 里绑定 `flywheel.on_new`;作业注册表新增 `flywheel-process`(参数 `limit`),供手动补跑。sink 回调整体 try/except,失败只 WARN。

**D13 标准化:一次 LLM,严格 JSON,坏输出降级**
Prompt 在 `app/prompts/flywheel.py::NORMALIZE_SYSTEM_PROMPT`:输入用户原话(优先 `original_question`,否则 `raw_question`)与已有示例,输出 `{"normalized_question": "标准 FAQ 式问题", "example_answer": "示例答案"}`。约束:标准问题 ≤ 200 字、单句、不含口语情绪词;示例答案基于常识与已知政策,**不编造具体数字**,不确定处写「以平台规则为准」。
解析走 `parse_json_object`(复用 query_rewrite 的容错解析);校验失败重试一次,再失败降级:标准化 = 原话截断 512 字,示例答案 NULL,`reason` 记 `normalize_fallback`。`normalized_question` 非空且 ≤512(列宽)才入队。
模型:`Settings.flywheel_model`,空则取 `llm_model`,temperature=0。

**D14 查重:候选 = 队列全部行,命中只累加,驳回即终审不复活**
Prompt `DEDUP_SYSTEM_PROMPT`:输入标准问题 + 候选列表(`id. 标准问题`),输出 `{"duplicate_id": <int|null>, "reason": "..."}`。候选为 `review_queue` **全部状态**的最新 50 行(`通过`/`驳回`也参与比对);候选空 → 跳过 LLM 直接新建。`duplicate_id` 必须命中候选集,否则按模型幻觉处理:记 WARN、该条跳过、`matched_review_id` 留 NULL 下轮重试(与标准化失败同款,不悄悄新建,免得喂出重复缺口)。参考教程实现同款选择,理由:
- **驳回即终审**:同一问题再落池若只比对 `待审`,会给审核人反复推送他已经关掉的缺口——队列churn 且审核人失去信任;
- **通过后的复发**:已通过的缺口再次被问到,说明「知识在库里但没检到」,本章只累加 `occurrence_count` 作为弱信号,不复活、不新建(该归因不在本章范围,见非目标)。
命中:`occurrence_count += 1`、`updated_at` 自动刷新;**状态不变**;把该 low_conf 行的 `matched_review_id` 指向命中行。
未命中:插 `review_queue`(occurrence_count=1, review_status='待审', ai_suggested_answer=示例答案),再把 low_conf 行 `matched_review_id` 指向新行。
两步写在同一 session 的同一事务里(仓储方法自提交的既有约定下,这里新增专用方法一次提交)。候选窗口固定 50 条:更老的缺口掉出窗口后,同一问题会新建一行待审——课程规模下可接受,页面按出现次数排序仍能一眼看到高频缺口。

**D15 审核通过 = 走 ch03 落库 + 向量化,两步都成功才置「通过」**
`POST /api/review/queue/{id}/approve` body `{approved_answer: str}`:
- 行必须存在且 `review_status='待审'`,否则 404/409;
- `approved_answer` strip 后非空,否则 422;
- 组装 `KnowledgeChunkORM(category="待补知识", questions=row.normalized_question, answer=approved_answer, section_path="人工审核补充", content_type="faq", is_key_clause=0, vectorize_status="pending")` → `KnowledgeChunkRepo.insert_chunks` → 对 pending 行跑 `run_phase_b`(复用 ch03 Phase B,批量小);
- 两步都成功才回写 `review_status='通过'`、`approved_answer`;
- **向量化失败(嵌入上游/Milvus 不可用)**:删除本次插入的 pending chunk(回滚,防重试造重复知识),状态保持「待审」,返回 502,页面提示可重试。参考教程实现同款「整体回滚」;若回滚也失败,ERROR 日志带 chunk id 并提示人工清理。这条保证验收 3(点通过后同问能答对)不是碰运气——没向量化就检索不到,不能假装通过。
- 幂等:重复 approve → 409「已审核」。
`POST /api/review/queue/{id}/reject`:仅 `待审` 可驳回,置「驳回」,不写知识库;已驳回的行对该缺口的查重仍生效(见 D14,驳回即终审)。

**D16 评估趋势:复用 ch04 指标,只跑生产策略,写 eval_runs**
在 `evals/run_rag_eval.py` 增加 `async def run_trend(session_factory) -> dict`:重置模块级 `_errs`,仅对 `GRADED_BUCKETS` 跑 `hybrid_rerank` 检索(Recall@5 / MRR,复用 `_search` + `rag_metrics`),再只对 hybrid_rerank 生成答案并跑忠实度裁判(新增轻量 `_faith_one`,不做覆盖度裁判,省一半外呼);D 桶不跑。返回 `{"recall_at_k": x, "mrr": y, "faithfulness": z, "detail": {per_bucket...}, "dataset_size": n, "skipped": k}`;任何一段全部失败 → 抛错,不落 0 分。
新作业 `app/jobs/eval_trend.py`:`run(triggered_by)`:调 `run_trend` → 插 `eval_runs`(triggered_by=定时/手动, dataset_size, metrics JSON)→ 返回摘要。手动入口:作业 `eval-trend`;定时:lifespan 在 `Settings.eval_interval_hours > 0` 且生产形态时起后台任务,按间隔调 `job_runner.start("eval-trend")`(串行锁天然与手动作业互斥,占用时跳过并 INFO)。
`GET /api/review/eval-runs?limit=20`:返回轮次列表(含各指标、与前一轮的 delta、连续下滑标记 `declining: ["mrr", ...]`),页面画趋势。

**D17 `/review` 页与聊天页 👎(Vibe Coding,不套 TDD)**
- 新 `app/static/review.html`(沿用 kb.html 的视觉令牌):顶部统计(待审数 / 今日入池 / 最近评估);左表待审队列(标准问题、出现次数、示例答案摘要),点击行展开详情(用户原话列表 + 召回片段卡片:角标、分数、原文),详情内「通过(答案可编辑)」「驳回」;下半区评估趋势(每指标一条横向条形/折线,显示最近两轮 delta,下滑红色)与意图成本表。
- `app/main.py` 新增 `GET /review` FileResponse;仅生产形态挂数据路由。
- `app/static/index.html`:`mountFeedback` 的 👎 改为 `POST /api/feedback`,锁定按钮逻辑不变;`ai.userText` 即 question,`conversationId` 取当前会话;成功/失败文案区分。
- 前端不写单测,手工验收;接口全部 TDD。

**D18 配置项(Settings 新增,全部进 `.env.example`)**
```text
LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_BASE_URL(默认 http://localhost:3000)
EVIDENCE_CONFIDENCE_THRESHOLD(由校准脚本回填,初值占位并在注释写明「先跑校准」)
FLYWHEEL_MODEL(空取 LLM_MODEL)
EVAL_INTERVAL_HOURS(默认 0 = 关;>0 起进程内定时器)
```
`langfuse_base_url` 走 `Settings`,显式构造客户端;不读 `LANGFUSE_HOST` 兼容名,文档写清。

**D19 可观测数据面:让「工具/检索结果」真正出现在 trace 里**
- `ToolRegistry.execute` 增加可选 `trace_config: RunnableConfig | None`,内部 `tool.ainvoke(args, config=trace_config)`;`tools` 节点与 `ticket_confirm` 节点把自己的 `config` 传进去 → 工具调用成为 generation 的兄弟 span,入参/出参可见。
- 检索节点(`retrieve_knowledge`、售后 `after_sales_retrieve`)调 `query_faq.ainvoke(..., config=config)`;query_faq 是 `@tool`,`ainvoke` 带 config 会产出 tool span,出参 JSON(证据列表)即检索结果,直接可看。
- 自检/售后取单等程序化调用同样透传 config(取单节点已有 config)。
- LLM prompt/输出由 LangChain 集成自动记录;token 取自 provider `usage_metadata`(流式最后一块聚合)。本地网关若不回 usage,Langfuse 侧 token 可能为 0——列为风险,验收时实测,若缺失则接受「token 以应用日志为准」并在 dev-notes 记录,不伪造数据。
- 节点本身:依赖 LangGraph 原生 chain 回调产生节点 span;验收 1 逐节点核对,若节点不出现则以显式 span 补(小改,不改变任何业务语义)。

**D20 数据与迁移**
`sql/ch09.sql` 原样执行(不改 DDL);`app/db/models.py` 增 `ReviewQueueORM`、`EvalRunORM`,并给 `LowConfidenceQuestionORM` 加两列。ORM 的 ENUM 与 DDL 中文值逐字一致。建表命令写进 README 本章段:`docker exec -i cs-ch02-mysql mysql -uroot -pcs_root_2026 ai_customer_service < sql/ch09.sql`(带 `SET NAMES utf8mb4` 已在文件内)。

## 4. 架构与数据流

```figure
                      ┌──────────── 生产装配(create_app)────────────┐
                      │ Settings.langfuse_* → Langfuse() 单例        │
                      │ build_graph(...).with_config(callbacks=[h])  │
                      └───────────────────┬──────────────────────────┘
                                          ▼
  /api/chat ──► GraphChatService ──► LangGraph 图 ──(每节点 span / LLM generation / tool span)──► Langfuse
                                          │                                  ▲
                                          │ classify_intent 判出意图           │ run_inline=True 回调
                                          └─ event(intent-tagged, tags) ─────┘  + propagate_attributes

  三个飞轮入口:
  ┌ query_faq 工具闸(低分/零召回)─┐
  ├ 图级 confidence_gate(<τ)──────┼──► low_confidence_questions ──► FlywheelProcessor
  ├ agent 自检【无法回答】────────┤        (retrieved_chunks 快照)      │ 标准化 → 查重
  └ POST /api/feedback(👎)───────┘                                     ▼
                                                        review_queue(去重缺口,occurrence_count)
                                                                      │ 人工审核 /review
                                                    通过 ─► knowledge_chunks ─► Milvus(Phase B)
                                                    驳回 ─► 关单

  eval-trend 作业 / 定时器 ─► evals.run_trend(Recall@5, MRR, Faithfulness)─► eval_runs ─► /review 趋势
```

## 5. 各面契约

### 5.1 观测装配(`app/core/observability.py` 新)
```python
def build_langfuse(settings) -> tuple[Langfuse | None, CallbackHandler | None]:
    # 无 key → (None, None);有 key → 显式 Langfuse(...) + CallbackHandler()
def shutdown_langfuse(client) -> None: ...   # flush + shutdown,异常只 WARN
```
`build_graph(...)` 增加可选参数 `callbacks: list | None = None`:编译产物 `.with_config({"callbacks": callbacks})`(None → 不挂,既有签名兼容)。main 只传生产构造的 handler。
单测用 fake handler(记录 run)验证「编译时挂一次、每轮 config 合并后仍带回调」。

### 5.2 置信度
```python
# app/services/evidence_confidence.py
GATE_WEIGHTS = (0.5, 0.25, 0.25)          # s1, 有效条数, 分差
def compute_evidence_confidence(evidence: list[dict]) -> tuple[float, dict]: ...
def snapshot_evidence(items: list[dict], limit: int = 5) -> list[dict] | None: ...
```
`confidence_gate(state, config)` 按 D10;`gate_route` 不变。

### 5.3 飞轮
```python
# app/services/flywheel.py
class FlywheelProcessor:
    def __init__(self, session_factory, llm, settings): ...
    def on_new(self, row_id: int) -> None: ...          # create_task + 单飞
    async def process_one(self, row_id: int) -> bool: ...
    async def process_pending(self, limit: int = 20) -> dict: ...
```
仓储(`app/repositories/review_queue.py` 新):
- `LowConfidenceRepo.list_unmatched(limit)` / `set_matched(row_id, review_id)` / `get(row_id)` / `list_by_review(review_id)`
- `ReviewQueueRepo.list(status, page, page_size)` / `get(id)` / `pending_candidates(limit=50)` / `insert_and_link(...)` / `increment(id)` / `approve(id, answer)` / `reject(id)`(后两者校验当前状态)
- `EvalRunRepo.insert(...)` / `list_recent(limit)`

### 5.4 API
| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/feedback` | 👎 落池 + checkpoint 回捞快照 |
| GET | `/api/review/queue` | 待审列表(分页、状态过滤) |
| GET | `/api/review/queue/{id}` | 详情:队列行 + 归并的用户原话与召回片段 |
| POST | `/api/review/queue/{id}/approve` | `{approved_answer}` → 知识库 + 向量化 |
| POST | `/api/review/queue/{id}/reject` | 驳回 |
| GET | `/api/review/eval-runs` | 评估轮次 + delta + 下滑标记 |
| GET | `/api/review/intent-cost` | Langfuse metrics 明细聚合(见 D7) |
| GET | `/review` | 静态页 |

全部只在生产形态(自建引擎)挂载,条件同 tickets/kb;`/review` 页面本身同 `/kb` 一样始终挂静态文件。

### 5.5 作业
`build_default_registry` 增 `flywheel-process`、`eval-trend` 两个闭包;`job_runner` 仍全局串行。定时器用 `job_runner.start`,不会与手动作业并行。

## 6. 模块布局

```text
app/core/observability.py           Langfuse 构造/关闭 + run_inline handler + tag_intent(新)
app/core/config.py                  5 个新配置项
app/services/evidence_confidence.py 置信度纯函数 + 快照构造(新)
app/services/flywheel.py            标准化/查重/入队处理器(新)
app/prompts/flywheel.py             NORMALIZE / DEDUP 两个 prompt(新)
app/repositories/review_queue.py    ReviewQueueRepo + EvalRunRepo(新)
app/repositories/low_confidence.py  insert 增 retrieved_chunks;list_unmatched/set_matched/get
app/services/low_confidence_sink.py on_new 回调 + retrieved_chunks 透传
app/graph/state.py                  evidence_confidence 键;LowConfSink 协议扩参
app/graph/nodes/preprocess.py       classify_intent 产出意图后调用 tag_intent
app/graph/nodes/retrieval.py        confidence_gate 升级;检索透传 config;快照
app/graph/nodes/agent.py            自检快照;工具 config 透传
app/graph/nodes/after_sales.py      检索/取单透传 config;落池快照
app/tools/knowledge.py              闸落池带快照
app/tools/after_sales.py            同上
app/tools/registry.py               execute(trace_config=...)
app/graph/builder.py                callbacks 参数 → with_config
app/services/graph_service.py       config 加 run_name/session_id
app/jobs/eval_trend.py              run_trend 落 eval_runs(新)
evals/run_rag_eval.py               run_trend() + _faith_one
evals/_calibrate_evidence_confidence.py  阈值校准(新)
app/api/routes_feedback.py          👎(新)
app/api/routes_review.py            /api/review/*(新)
app/static/review.html              后台页(新)
app/static/index.html               👎 接后端
app/db/models.py                    ReviewQueueORM / EvalRunORM / 两列
app/main.py                         装配 Langfuse、飞轮、路由、定时器、/review
docker-compose.langfuse.yml         Langfuse 自部署(新)
scripts/langfuse_intent_cost.py     意图成本命令行取证(新)
sql/ch09.sql                        原样执行
```

## 7. 测试与验收映射

**TDD(代码类)**
- 置信度纯函数:空证据、单条、s1=s2(分差 0)、n_eff 边界、权重和;快照截断与空值。
- `confidence_gate`:过/拦两路;拦下调用 fake sink 且 `evidence_pooled=True`;空证据不重复落池;state 写 `evidence_confidence`。
- 落池通道:`retrieved_chunks` 透传到 ORM;`on_new` 在提交后被调用;on_new 抛错不影响主流程。
- 飞轮:标准化 JSON 解析成功/坏输出降级;查重命中累加不新建 + 回写 matched(含命中已驳回行,状态不变);未命中新建 + 回写;候选空跳过 LLM;duplicate_id 越界记 WARN + 留 NULL 下轮重试;单飞锁;失败行留 NULL。
- 审核 API:通过写 chunk + 调向量化(fake)成功才置「通过」;向量化抛错 → 502、状态仍「待审」、已插 chunk 被删;非待审 409、空答案 422、驳回;详情聚合多行原话。
- 👎 API:checkpoint 命中/不命中/无快照三路;DB 失败 503。
- 评估趋势:`run_trend` 用 fake 检索/裁判产出指标;落表字段;delta 与 declining 计算。
- 意图成本:fake metrics client 的行解析与排序;未配置 503。
- 图装配:callbacks 只挂一次且 `aget_state` 仍可用(fake handler)。
- 集成(真 MySQL):ch09 DDL 对齐、ORM 读写、approve→chunk 落库。

**数据类验证(替代 TDD)**
- 标准化 prompt:手标 8 条口语问题(含情绪、错别字、多意图),真模型跑,标准问题「保义、可检索、≤200 字」≥7/8 通过;不达标改 prompt,最多两轮。
- 查重 prompt:手标 6 组(3 组同义、3 组不同),真模型跑,6/6 判对;偏了改 prompt 最多两轮。
- 置信度阈值:校准脚本按 D10 的取样口径(先模拟工具闸、只算放行子集)在评估集上产出 τ 与误放/误拒率,记录在 `data/evidence_confidence_calibration.json` 与 dev-notes;目标 D_oob 误放 ≤ 1/10、可答误拒 ≤ 1/50(分母均为工具闸放行后的题);达不到则原样记录数字并请用户裁定。(评估集于 2026-11-12 扩至 **75 题,其中 D_oob_hard 15 条仅用于校准**;原「60 题」为扩集前口径。)
- 意图标签链路(端到端实证):起 Langfuse,连问三类意图各 3 轮 → 用 D7 的查询脚本能按意图列出 token;若标签为空,依次核查 `run_inline`、event 观测、metrics 端点,修正后重跑,直到通过(这是验收 5 的唯一硬标准)。

**验收映射**
1. Langfuse 任意请求展开完整链路 → 起 compose,对话后 UI 核对(节点/LLM/工具/证据/token/耗时)。
2. 问知识库没有的问题 → 兜底话术 + 待审队列出现该问;详情显示原话 + 召回片段。
3. 审核页通过 → 同问再答对(飞轮闭环)。
4. 聊天页 👎 → 问题池落 `user_feedback` → 标准化查重后入待审。
5. 意图 token 汇总:页面表格 + `scripts/langfuse_intent_cost.py`。
6. 评估流水线跑两轮 → `/review` 趋势对比。

## 8. 风险

- **Docker Hub 不可达**:已实测 `docker.m.daocloud.io` 可拉 `langfuse/langfuse:4`;postgres/clickhouse/redis/minio 同前缀待实测,若个别镜像缺失,改用其它镜像站或本机已有镜像,不自行换方案(影响面只在 compose 文件)。
- **Langfuse 首次启动依赖多**(Postgres/ClickHouse/Redis/MinIO),首次拉起 2-3 分钟;验收脚本给健康检查等待提示。
- **SDK 5.x 细节漂移**:只用少量稳定接口;若 metrics 端点/字段与文档不符,按 D2/D7 先回落到同仓库参考教程实现实测过的 `api.legacy.metrics_v1`,仍不行则记录并问用户,不换 Langfuse 方案。
- **`run_inline=True` 的延迟代价**:回调内联在请求协程执行,单轮收尾多占几毫秒到几十毫秒;若流式体验明显变差,可改为仅根 run 内联(子 run 默认)并复测标签是否仍落 —— 记录实测结果。
- **trace 级 tags 落到 observation 行的版本差异**:D7 的 (tags, traceId) 明细聚合已规避分组差异;若连明细里 tags 都为空,则改为「从 trace 列表按 tag 找 traceId,再按 traceId 查 observations」的第二条路径(接口同样已实测过的 `observations.get_many`)。
- **流式 usage 缺失**:本地 OpenAI 兼容网关可能不回 usage → Langfuse token 为 0;实测后记录,应用侧日志仍可取证,不伪造。
- **InMemorySaver 边界**:👎 回捞只在同进程、最新一轮有效;重启或旧轮次为空(产品语义即「尽力」)。
- **图级闸误拒售后轮**:阈值在知识题上校准,售后政策问法可能分布不同;首轮实测后若误拒明显,记录并提出调阈值/分路问题,请用户裁定。
- **评估作业成本**:每轮约 50 题生成 + 50 次裁判,单轮数分钟;定时器默认关,验收手动两轮。
- **毒丸行**:无「处理中」列,连续失败靠进程内计数跳过;重启后可能重试,课程规模可接受。
- **`sources` 已发但被闸拦**:前端角标只在被引用时弹出,不会误导;不改事件顺序。
