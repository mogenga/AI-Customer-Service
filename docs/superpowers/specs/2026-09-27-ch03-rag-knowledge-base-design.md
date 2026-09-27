# ch03 RAG 知识库(向量语义检索)设计文档

- 日期:2026-09-27
- 状态:已评审定稿(brainstorm 阶段用户确认,spec 评审待过)
- 前置:ch02 Function Calling 工具链已交付;「邮费是多少」漏召回已留痕挂账本章(ch02 验收 3)
- 表结构:用户预制 `sql/ch03.sql`(knowledge_chunks + qa_extraction_staging),DDL 不改

## 1. 目标与非目标

### 目标

1. **离线建库·文档处理**:知识文档(退货政策、商品 FAQ、售后手册,Markdown,样例由实现者撰写)按标题层级结构感知切分;超长内容递归切;块间加重叠且裁到最近句号;大表格按行切时每块复制表头
2. **离线建库·对话挖知识**:从历史客服对话(messages 表)挖知识的定时任务,分批喂 LLM 抽取问答对,先进暂存表、再整体去重入库
3. **落库结构**:每条知识带 category / questions / answer 三字段,拼一段文本做向量化;商品 FAQ 与挖出的问答对 questions 填真实问法,政策手册类 questions 填所在章节标题、category 填上级标题路径;另带章节路径、内容类型、是否关键条款、前后块指针四类元数据,只存不进向量
4. **双写落库**:MySQL `knowledge_chunks` 当原文权威源;Milvus 集合 `knowledge` 存向量;先写 MySQL 记「待向量化」→ 写 Milvus 拿 vector_id 回填 → 状态转「已向量化」;按主键幂等,中断可重跑
5. **在线检索**:问题向量化后到 Milvus 按相似度取 Top-K,替换 query_faq 的关键词查表实现;**工具入参出参契约不变**

### 非目标(本章不做)

- 关键词召回、混合检索、重排——本章只跑 dense 向量单路
- 语义级(向量相似度)去重——去重用归一化文本精确匹配
- 知识文档增量更新——文档内容变更走 `--rebuild` 全量重建
- 多路召回调参、召回质量深度优化(评估集只做验收级断言)

### 验收标准

1. 「邮费是多少」这类换说法的问题,现在能召回运费说明并答对(ch02 漏召回翻正)
2. 故意中断建库任务再重跑,漏向量化的块能被捡起补齐

## 2. 技术选型(已定,不换;实现前须查 Context7 最新文档)

| 项 | 选择 | 说明 |
|---|---|---|
| 嵌入模型 | BGE-M3(SiliconFlow 托管,模型名 `BAAI/bge-m3`),1024 维 | OpenAI 兼容 `/embeddings` 端点;用已有 `langchain-openai` 的 `OpenAIEmbeddings` 直连,**零新增 embedding 依赖** |
| 向量库 | Milvus,docker compose standalone(milvus + etcd + minio) | Milvus Lite 不支持 Windows(官方文档确认:仅 Ubuntu ≥ 20.04 / macOS ≥ 11),用户已确认 compose 方案;客户端 pymilvus(新增依赖) |
| 原文权威源 | MySQL `knowledge_chunks`(用户预制 DDL) | 检索后按 id 回查 MySQL 拼出参,「权威源」落地为物理事实 |
| 挖矿 LLM | 现有 `get_chat_model`(doubao-seed-2-0-mini,火山方舟),temperature=0 | 复用 ch02 唯一模型构造处 |
| 定时任务形态 | 独立 CLI 脚本(`python -m app.jobs.mine_qa [--loop N]`),单轮跑完退出,`--loop N` 常驻循环;常驻调度交给外部(cron / 任务计划程序) | 零新依赖,用户已确认 |
| 包管理 | uv + pyproject.toml;新增依赖仅 `pymilvus` | |

## 3. 架构与数据流

```
data/knowledge/*.md(退货政策 / 商品FAQ / 售后手册)
     │ ① 建库 CLI:uv run python -m app.jobs.build_knowledge [--rebuild]
     ▼
loader(标题树解析)→ chunker(结构感知切分/超长递归/重叠句界/表格复制表头)
     ▼
MySQL knowledge_chunks(vectorize_status=pending)←—— 原文权威源
     │ ② 批量向量化:SiliconFlow BAAI/bge-m3(OpenAIEmbeddings)
     ▼
Milvus 集合 knowledge(upsert,pk = MySQL chunk id)
     │ ③ 回填 vector_id(= str(id))→ vectorize_status=done(每批一个事务)
     │
在线:query_faq(问句)→ embed → Milvus Top-K(cosine)→ MySQL 按 id 回查 → 原样出参 JSON
挖矿:uv run python -m app.jobs.mine_qa [--loop N]
     messages 表历史会话 → 分批 LLM 抽 QA 对 → qa_extraction_staging(extracted)
     → 整体去重(kept/discarded)→ 入 knowledge_chunks(pending)→ 走同一个 ②③
```

### 目录增量

```
app/
  knowledge/
    loader.py            # Markdown → section 树(标题层级解析)
    chunker.py           # section 树 → chunk 列表(§4 算法);纯函数可单测
    embeddings.py        # get_embedder(settings):OpenAIEmbeddings 指向 SiliconFlow,唯一构造处
    milvus_store.py      # 集合存在性/创建/upsert/search_ids;Milvus 只懂向量不懂业务
    texts.py             # category+questions+answer 拼向量化文本、归一化工具(纯函数)
  repositories/
    knowledge_chunks.py  # 三元组查重、批量插、捞 pending、回填 vector_id 置 done
    qa_staging.py        # staging 批量插、拉 extracted、置 kept/discarded、清空
  jobs/
    build_knowledge.py   # 建库 CLI:Phase A(chunk 落库)+ Phase B(向量化回填)
    mine_qa.py           # 挖矿 CLI:分批抽取 → 暂存 → 去重 → 入库(复用 Phase B)
    seed_conversations.py# 演示用:灌模拟历史会话(刻意覆盖文档没有的主题)
  prompts/
    qa_mining.py         # 抽取 prompt(纯 Prompt 产出,验证走标注样例评估)
  tools/
    knowledge.py         # 重写内部:embed → milvus top-k → MySQL 回查;契约不变
data/knowledge/          # 三份样例 Markdown(运费政策在内,验收 1 靶子)
sql/ch03.sql             # 用户已预制,不改
docker-compose.yml       # + milvus/etcd/minio 三服务
tests/                   # §7
evals/
  run_retrieval_eval.py  # 标注问法集 ≥10 条(§7)
  run_extraction_eval.py # 抽取标注比对(§7)
  run_tool_eval.py       # ch02 已有,本章改「邮费」case 预期(0 行 → ≥1 行)
```

`app/core/config.py` 增配置段:`embed_base_url` / `embed_api_key` / `embed_model` / `milvus_uri` / `milvus_collection`(默认 knowledge)/ `chunk_max_chars`(500)/ `chunk_overlap_chars`(80)/ `embed_batch_size`(64)/ `faq_top_k`(3)/ `mine_batch_sessions`(20)。`.env.example` 同步补注释。

## 4. 切分算法规格(chunker,已定稿)

1. **结构感知**:`#/##/###` 标题层级解析成 section 树,叶子 section 产 chunk;字段统一规则——`questions` = 本节标题(商品 FAQ 的 `###` 即问题原句,天然满足「真实问法」;政策手册即章节标题),`category` = 上级标题路径(如 `退货政策 > 特殊商品`;无上级回退文档 H1),`answer` = 本节正文,`section_path` = 完整路径(元数据);非叶子标题若有直接正文,正文单独成块
2. **超长递归切**:单块上限 `chunk_max_chars`(默认 500 字),分隔符层级 `\n\n → \n → 句号 → 硬切` 逐级降级递归
3. **重叠句界**:相邻块重叠 `chunk_overlap_chars`(默认 80 字),拼接点裁到最近句号,不出半截话
4. **表格**:超长 Markdown 表格按行分组切块,每块首行复制表头;表格不与普通文本混块,表前引导句归上一文本块
5. `is_key_clause`:规则词表打标(「不予/仅/必须/禁止/N 天内」类硬条款),元数据只存不进向量,本章不做 LLM 判定
6. `prev_chunk_id` / `next_chunk_id`:同一来源文档内按产出顺序串链,首尾置 NULL

## 5. 双写幂等与断点续跑(已定稿)

- 建库两阶段:**Phase A**(chunk 归一化三元组 `(category, questions, answer)` 匹配已有行,存在跳过,新行插 pending)/ **Phase B**(`WHERE vectorize_status='pending'` 捞批 → 批量 embed → Milvus **upsert**(pk=id;官方文档:insert 不查重 pk 会产生重复行,覆盖语义必须 upsert)→ 每批一个 MySQL 事务回填 vector_id 并置 done)
- 顺序不变式:**done 蕴含 Milvus 已写入**。Milvus 写完、MySQL 提交前崩 → 重跑时该批仍 pending,Milvus 重 upsert 同 pk 覆盖,闭环成立
- Milvus 集合不存在自动创建(固定名/1024 维/COSINE);`--rebuild` 清空 knowledge_chunks(**DELETE 而非 TRUNCATE——prev/next_chunk_id 自引用外键使 TRUNCATE 失败**)+ drop Milvus 集合后全量重建;注意 --rebuild 连挖矿入库的 QA 一并清掉(staging 默认保留,重跑挖矿可恢复)
- 挖矿入库复用 Phase B;`qa_extraction_staging` 建库完成后可 `--clean` 清空,默认保留

## 6. 挖矿管道(已定稿)

1. messages 按 conversation_id 分组、时间序拼对话文本(role user/assistant)
2. 每批约 `mine_batch_sessions` 个会话独立调一次 LLM(temperature=0),prompt 输出 JSON 数组 `[{question, answer}]`,只抽有知识价值的问答
3. 写 staging(extracted,batch_no 按批生成,source_ref 记会话 id)
4. 全部 extracted 拉平:归一化(strip + 空白折叠)后①暂存内互去重 ②对 knowledge_chunks **全部已存行**(含文档 chunk,不只 mined_qa)去重——匹配目标为已存行的 questions 字段按换行拆分后的每条问法 → kept / discarded
5. kept 入 knowledge_chunks(category=`对话挖掘`,content_type=`mined_qa`)→ Phase B
6. 抽取 prompt(TDD 例外):按工作要求以标注样例评估替代单测——样例对话含应抽/不应抽干扰项,比对抽取结果

## 7. 测试 / 评估与验收映射

| 层 | 内容 | 依赖 |
|---|---|---|
| 单测 | chunker 四规则(结构感知/递归/重叠句界/表格表头)各一组用例;拼向量文本、归一化去重纯函数 | 无 |
| 集成 | 双写状态机(pending→done、vector_id 回填)、Phase A 不重复、Phase B 中断重跑捡起(embed 批次调小,第一批后人为抛异常,重跑断言全 done 且 Milvus 无重复)、staging 去重入库、Milvus 建集合/插/查/回查 | 真 MySQL + 真 Milvus(compose),连不上自动 skip,沿用 ch02 integration marker 风格 |
| 评估 | `run_retrieval_eval.py`:≥10 条标注问法(含「邮费是多少」及换说法变体),断言召回目标块;`run_extraction_eval.py`:抽取标注比对;**ch02 `run_tool_eval.py`「邮费」case 预期从 0 行翻正为 ≥1 行;前置:compose 起库 + `build_knowledge` 已跑完——query_faq 不再读 faq 表,该前置对全部依赖 faq 行数的 case(含「退货政策是什么」)生效,知识库为空时必然翻红** | 真 SiliconFlow + 全链路 |

手动验收:compose 起 MySQL+Milvus → 建库 → 挖矿(先灌 seed 对话)→ curl/聊天页问「邮费是多少」验证回答引用运费政策;kill 建库进程再重跑验证补齐。runbook 进 README ch03 段。

## 8. 风险与既决事项

- **Milvus Lite 不支持 Windows**:官方文档确认,已否决内嵌方案,走 compose standalone(用户确认)
- **SiliconFlow API 可用性**:query_faq 在线路径新增外网依赖;失败由 ToolRegistry 现有「永不抛出」兜成错误 JSON,模型向用户致歉——不新增兜底机制
- **在线检索无相似度阈值**:Top-K 直出不过滤低分——阈值过滤属重排范畴,本章不做。空结果两条路径要分清:Milvus/ embed **异常**走 ToolRegistry 既有兜底(错误 JSON,模型致歉),query_faq 内部不 try/except 吞异常;`{"results": [], "hint": ...}` 分支只在**零召回**(集合为空/回查不到行,非异常)时触发
- **SiliconFlow bge-m3 已知偶发空/非法向量**(第三方集成报告,HTTP 200 但向量无效):embed 路径对返回向量做维度=1024/非空校验;坏向量的处置不是客户端重试(HTTP 重试管不到 200 响应的内容),而是**当批中止 → Phase B 整体失败 → 重跑从 pending 捡起**(§5 幂等闭环兜底)
- **挖矿与文档语义重复**:精确归一化去重不拦语义重复(如挖出「运费谁出」vs 文档「邮费政策」),已声明本章接受;seed 对话刻意覆盖文档没有的主题,演示挖矿增量价值
- **演示数据**:三份样例知识文档与 seed 历史对话由实现者撰写,运费政策是验收 1 的靶子;ch02 faq 表不迁移,query_faq 不再读 faq 表(faq 仓退居原始录入,与 ch02 预留注释一致)

## 9. 决策留痕(brainstorm 阶段用户确认记录)

| 决策点 | 结论 |
|---|---|
| 嵌入服务 | SiliconFlow API(用户选,非推荐项 Ark) |
| Milvus 部署 | 首答「pip 安装 pymilvus」→ 查官方文档证实 Milvus Lite 不支持 Windows 后停下追问 → docker compose standalone |
| 定时任务形态 | 独立 CLI 脚本(--loop N 循环,外部调度) |
| query_faq docstring | 放宽:入参名/类型与出参 JSON 形状不动,描述改「用户问题原话或核心语义」 |
| Milvus schema | 方案 A 极简 `{id INT64 pk, vector FLOAT_VECTOR(1024)}` + MySQL 回查(否决镜像字段方案 B) |
