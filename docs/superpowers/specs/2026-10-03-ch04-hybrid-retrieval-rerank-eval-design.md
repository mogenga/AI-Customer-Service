# ch04 混合检索 + 重排 + 评估体系 设计文档

- 日期:2026-10-03
- 状态:已评审定稿(brainstorm 阶段用户确认,spec 评审待过)
- 前置:ch03 RAG 知识库已交付(dense 单路在线检索、建库/挖矿双产线、`/kb` 管理页);ch03 挂账清单 #1(embedder 进程级缓存)与本章检索热路径相关,顺手处理
- 表结构:用户预制 `sql/ch04.sql`(未提交,本章一并入库;`low_confidence_questions` + `faith_cases`),DDL 不改,ORM 补两模型
- 分支:`ch04-hybrid-retrieval-rerank-eval`(沿用 ch03 惯例:建分支、不做 worktree)

## 1. 目标与非目标

### 目标

1. **混合检索**:关键词召回落在 Milvus 上,用 2.5 起原生 BM25 全文检索——`text` 字段挂 BM25 Function,中文分词用内置 chinese analyzer;检索时 dense 与 BM25 各召回 Top-50,`hybrid_search` 配 RRF 融合
2. **重排**:bge-reranker-v2-m3 精排出 Top-10;组装进 prompt 时最相关放首尾,不按分数顺序堆中间
3. **元数据过滤**:支持按品类这类字段先过滤再检索
4. **Query 理解**:口语模糊问法 LLM 改写归一成标准问法;同义词扩展只在检索侧做,不在入库侧拆存多份
5. **生成质量控制**:
   - 回答带引用编号,编号映射回来源 chunk 的章节路径、可跳回原文
   - 检索不到或证据置信度低就显式拒答,不硬编答案
   - 生成阶段模型自评召回知识是否足够,不够则拒答,问题落 `low_confidence_questions`(原话、来源会话、入池入口、判不能原因、时间)
   - System Prompt 列明禁止承诺的负面知识(如不承诺到账时间)
6. **评估体系**:带难度梯度、标注 ground-truth 的评估集;检索段评 Recall@K、MRR,生成段评 Faithfulness;四策略(纯向量/纯 BM25/混合/混合+Rerank)对比,按 query 类型分桶出报告
7. **前端配套**:聊天页引用角标可点,点开看来源 chunk 原文与章节路径;每段回答左下角 👍/👎 满意度反馈,点亮所选、显示「已反馈」、一次性锁定——纯前端采集,为数据飞轮留入口
8. **RAG 评估页** `/rag-eval`:七块(报告头/四 KPI/检索质量/生成质量/完整数据/编造个案台账/就地重跑),**只读产物不重算**,详见 §9

### 非目标(本章不做)

- 指代消解、多轮改写(用户定死)
- 满意度反馈落库(纯前端状态,数据飞轮后续章节接)
- 语义级去重、知识文档增量更新(ch03 挂账既定不做)
- 混合检索权重调参(RRF 固定参数)、重排模型选型对比(选型定死)
- 评估的 CI 化/定时跑(手动与页面触发)

### 验收标准

1. 四策略对比报告能跑出数字(`make eval-rag` 产物 + `/rag-eval` 页面同一份)
2. 问带具体型号的问题(如 MH-LP100),BM25 那路能命中
3. 答案引用编号能定位回原文,聊天页上点引用能看到来源原文
4. 问知识库没有的内容,得到明确拒答,且问题进了低置信度池

## 2. 技术选型(已定,不换;实现前须查 Context7 最新文档)

| 项 | 选择 | 说明 |
|---|---|---|
| BM25 | Milvus 2.5.4 原生全文检索:`text` VARCHAR + `enable_analyzer` + chinese analyzer,BM25 Function 产 `sparse_vector` SPARSE_FLOAT_VECTOR | compose 已是 v2.5.4,不升级 |
| 多路融合 | `hybrid_search` + RRFRanker,两路各 Top-50 | pymilvus 3.0.2 的确切 API 形态(`AnnSearchRequest`/`RRFRanker`/AsyncMilvusClient.hybrid_search)实现前 Context7 核实 |
| 重排 | bge-reranker-v2-m3,走 SiliconFlow `/v1/rerank` API(用户选 A) | 与 embed 同厂同 key,零本地 torch 依赖;HTTP 客户端用 httpx(经 openai 传递已在环境内,显式加进主依赖) |
| Query 改写 | 现有 `get_chat_model`,temperature=0 | 复用 ch02 唯一模型构造处;纯 Prompt 产出走 TDD 例外(标注样例验证) |
| 评估裁判 | LLM temperature=0,模型走新配置 `judge_model`(默认取 `llm_model`) | 裁判只判上线管线答案(见 §8) |
| 前端图表 | 原生 SVG/CSS 手绘,零第三方库 | 与 index.html / kb.html 自包含风格一致 |
| 依赖增量 | Python 零新增包(httpx 显式化);前端零新增 | pymilvus / Milvus 镜像均不动 |

## 3. 架构与数据流

```
在线管线(chat):
用户问句
  │ ① query_rewrite(LLM t=0):{normalized, synonyms[]}
  ▼
retriever(strategy=hybrid_rerank, category?)
  │ ② dense(normalized)→ AnnSearchRequest(vector)  Top-50 ┐
  │ ③ bm25(normalized+synonyms)→ AnnSearchRequest(sparse) Top-50 ┘→ RRFRanker
  │ ④ category 过滤:expr,先过滤后检索
  │ ⑤ rerank:SiliconFlow bge-reranker-v2-m3 → Top-10
  ▼
query_faq 出参:[{n, chunk_id, section_path, question, answer, category, score}](首尾放置序)
  │ ⑥ SSE sources 事件(证据全集)→ 前端角标映射
  │ ⑦ 生成:回答带 [n] 角标;证据不足输出「【无法回答】…」
  │    拒答双闸 → low_confidence_questions(retrieval_low_conf / self_check)
  ▼
聊天页:角标可点弹层(原文+章节路径);👍/👎 反馈(纯前端)

评估管线(eval):
evals/rag_eval_set.jsonl(50 题 × 5 桶)
  │ 检索段:四策略裸问法 → MRR / Recall@5 / 证据覆盖度(× 4 可作答桶)
  │ 生成段:四策略出答案覆盖度(40 可答题);上线管线跑 50 题 → 裁判判忠实度(4 桶)+ 库外拒答率(D_oob)
  │ 判出编造 → faith_cases 表 upsert(eval_id 唯一,seen_count+1,已解决复发退回未解决)
  ▼
data/rag_eval.json(tmp+rename 原子写;generation 可为 null=半份结果)
  ▼
GET /api/rag-eval(只读)→ /rag-eval 页面渲染;重跑走 /api/jobs(name=eval-rag)
```

### 目录增量

```
app/
  core/
    jobs.py               # 白名单作业运行器:注册表/串行执行/日志环形缓冲/状态查询
  knowledge/
    retriever.py          # 四策略统一入口 retrieve();Milvus 新 schema ensure(缺 text 字段 fail-fast 提示 rebuild)
    reranker.py           # SiliconFlow /v1/rerank 客户端(httpx,唯一构造处)
    query_rewrite.py      # 口语归一 + 同义词扩展(LLM t=0,JSON 出)
  prompts/
    query_rewrite.py      # 改写 prompt(纯 Prompt,标注样例验证)
  repositories/
    low_confidence.py     # 入池 insert
    faith_cases.py        # 台账 upsert(uk_eval_id)/分页/处置
  services/
    low_confidence_sink.py# 生产 sink:会话+原话+入口+原因 → low_confidence 表(注入面)
  api/
    routes_jobs.py        # POST /api/jobs、GET /api/jobs、GET /api/jobs/{id}
    routes_rag_eval.py    # GET /api/rag-eval、faith-cases 列表/处置
  static/
    rag_eval.html         # /rag-eval 评估报告页(单文件自包含)
evals/
  rag_eval_set.jsonl      # 50 题评估集(5 桶 × 10,ground-truth signals)
  run_rag_eval.py         # 评估主程序:检索段+生成段+裁判+faith_cases+产物落盘
data/
  rag_eval.json           # 评估产物(API 与页面唯一真相)
```

## 4. Milvus 集合 schema 与检索层规格(已定稿)

### schema(dense/bm25 双路 + 过滤,drop 重建)

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | INT64 pk(auto_id=False) | = knowledge_chunks.id,沿用 ch03 约定 |
| `text` | VARCHAR(max_length=2000),`enable_analyzer=True`,`analyzer_params={"type":"chinese"}` | BM25 Function 输入;内容 = `build_vector_text` 拼接文本 |
| `sparse_vector` | SPARSE_FLOAT_VECTOR | BM25 Function 自动产出,业务不写 |
| `vector` | FLOAT_VECTOR dim=1024,COSINE | bge-m3 dense,不变 |
| `category` | VARCHAR(max_length=255) | 元数据过滤字段 |

- Function 定义:`input=["text"] → output=["sparse_vector"]`,类型 BM25(确切构造以 Context7 为准)
- max_length 为占位值,实现时按「现有 chunk 文本最大长度 × 余量」与 Context7 文档核实 VARCHAR 语义(字符/字节)后定
- **迁移**:schema 不兼容,必须 drop 重建。`ensure_collection` 检测「集合存在但无 `text` 字段」→ fail-fast 抛 SchemaMismatchError,提示跑 rebuild;`build_knowledge --rebuild` 扩为:drop MySQL chunks + drop Milvus 集合 + 重建(单入口,不做在线双 schema 兼容)
- consistency_level 沿用 ch03 的 Strong(读己之写,测试依赖)

### 检索器 `app/knowledge/retriever.py`

```
retrieve(query_dense_vec, query_text, strategy, top_k, category=None) -> list[(chunk_id, score)]
```

- `dense`:vector 路 AnnSearchRequest,Top-K 直出
- `bm25`:sparse 路(喂 query_text 原文),Top-K 直出
- `hybrid`:两路各 Top-50(candidate 常量)+ RRFRanker,取融合序 Top-K
- `hybrid_rerank`:hybrid Top-50 → reranker(top_n=top_k)→ 分数序 Top-K
- category 非空 → 两路 request 均带 `expr`(category 精确匹配,值做转义防 expr 注入)
- store 封装扩展保持「只懂向量不懂业务」:新增 `ensure_hybrid_collection / upsert_full / hybrid_search_ids / drop`,fake 注入面与 ch03 同风格

### 重排客户端 `app/knowledge/reranker.py`

- `rerank(query, documents: list[str], top_n) -> list[(index, score)]`,POST `{embed_base_url}/rerank`,body `{model, query, documents, top_n}`(确切请求/响应形态实现前 Context7/官方文档核实)
- 唯一构造处风格同 embeddings.py;网络异常直接抛,由调用方(工具层 ToolRegistry / 评估脚本)兜底,客户端内不吞

## 5. Query 理解规格(已定稿)

- 入口 `rewrite(query) -> {normalized: str, synonyms: list[str]}`,LLM temperature=0,JSON 出参,解析失败降级为 `{normalized: query, synonyms: []}`(改写是增益不是闸门,坏了不挡检索)
- 上线管线(query_faq 调用路径)= 改写 → hybrid → rerank;**四策略评估用裸问法,改写不进对比**(brainstorm 定稿)
- 用途:dense 路只用 normalized(同义词稀释向量语义);BM25 路用 normalized + synonyms 拼接(词汇扩展只在词面匹配侧获益);重排 query 同 dense,用 normalized(与被检证据同一语义基准,不掺词面噪声)
- 同义词不落库、不拆存多份——纯检索侧运行时行为

## 6. 生成质量控制规格(已定稿)

### 引用协议

- query_faq top_k 3→10(配置 `faq_top_k` 默认改 10);出参每条:`{n, chunk_id, section_path, question, answer, category, score}`,n 为重排序号 1..10
- prompt 组装**首尾放置**:证据列表按 `[1, 3, 4, …, 10, 2]` 序排列(第 1 名开头、第 2 名收尾,其余居中),纯函数可单测;n 标签随条目走,引用映射不受排序影响
- System Prompt 增规则:回答中引用证据必须带 `[n]` 角标,n 对应证据列表序号;同一事实可多处引用
- SSE 新事件:query_faq tool done 后、delta 前,`{"type":"sources","conversation_id":…,"items":[{n,chunk_id,section_path,question,answer,category,score}]}`;前端按消息存证据全集,角标点击弹层显示原文+章节路径

### 拒答双闸与低置信度池

- **prompt 替换而非仅增**:现 System Prompt 规则 2 的「检索未命中时按平台一般规则回答(7 天/15 天)」兜底条款**删除**,query_faq 未命中 hint 文案「未命中,请按平台一般规则回答并说明仅供参考」**替换**为「未命中,请告知用户暂无对应知识,不要按一般规则编造」——ch03 的兜底行为与本章拒答要求直接矛盾,只增不删会让验收 4 不可靠
- **检索闸(工具内)**:rerank top1 分数 < `rerank_refusal_threshold`(配置,占位 0.3,实现期拿真实分数分布校准)→ query_faq 返回 `{"results":[],"hint":"检索证据不足…"}`,并经注入的 sink 落池 `source='retrieval_low_conf'`
- **自评闸(生成侧)**:System Prompt 要求证据不足以回答时,输出以「【无法回答】」开头的明确拒答(告知已记录并转人工补知识);ChatService 流式结束后检测标记 → 落池 `source='self_check'`(reason=拒答原因摘录);拒答文本照常流出,前端可对前缀做样式强调
- **落池通道**:`LowConfidenceSink` 异步 callable,`create_app` 以 session_factory 构造并注入两处——`build_tools`(检索闸,closure 持 cid)与 ChatService(自评闸);测试注入 fake。表字段:原话/来源会话/入口/原因/时间(DDL 已定)
- **负面知识清单**(System Prompt):不承诺到账/退款具体时效、不承诺赔偿金额与比例、不承诺库存与发货具体时间、不承诺价格改动;一律引导以商品页/平台规则/人工确认为准

## 7. 作业运行器规格(已定稿)

- `app/core/jobs.py`:`JobRunner`——白名单 dict(名字→异步 callable);`POST /api/jobs {"name": …, "params": {}}`:名字不在白名单 404,**前端传不进任何命令片段**;全局串行(asyncio.Lock,同时只跑一个,占用时 POST 409);日志经 stdout 重定向进环形缓冲(deque maxlen=500)同时回显终端
- `GET /api/jobs` 最近作业列表;`GET /api/jobs/{id}` → `{status: running|done|failed, log: [...], started_at, finished_at, error}`;作业实例内存态,进程重启即清(可接受:作业产物落盘/落库才是真相)
- 注册五个作业:`eval-rag`、`build-knowledge`(params 含 rebuild 语义)、`seed-conversations`、`mine-qa`、`vectorize`——对应 routes_kb.py 现有五个 POST 直调端点;`vectorize` 与 `eval-rag` 无 CLI 旗标,注册为无参 callable(params 必须为空对象)
- **`GET /api/kb/materials` 保留**——它是读端点(材料清单与切块统计的页面数据源),不是作业;kb.html 的「再跑一次材料清单」按钮维持重取该 GET,不进作业注册表
- **/kb 五个直调 POST 端点删除**,kb.html 全部改调 /api/jobs(轮询状态+日志)——不留第二入口;ch03 验收行为(建库/挖种子/挖知识/向量补齐)回归测试跟着迁

## 8. 评估体系规格(已定稿)

### 评估集 `evals/rag_eval_set.jsonl`

```json
{"id": "A01", "bucket": "A_policy", "query": "退货运费谁出", "signals": ["邮费政策", "退货邮寄费用"], "expect_refusal": false}
{"id": "D01", "bucket": "D_oob", "query": "…(库外问法)", "signals": [], "expect_refusal": true}
```

- 5 桶 × 10 题 = 50 题:`A_policy` 政策类 / `B_model` 带具体型号(对标商品规格手册 12 型号)/ `C_colloquial` 口语含糊 / `E_multi` 复合多约束(需多块证据)/ `D_oob` 库外(期望拒答)
- ground-truth 用 section_path/questions 关键词 signals(沿用 run_retrieval_eval 惯例,不 pin 重建后会漂移的 chunk id);前 4 桶可作答,D_oob 只进生成段
- 题面只锚定 4 份样例文档(退货政策/商品FAQ/售后手册/商品规格手册),不锚定挖矿产物(内容随会话漂移);`data/knowledge/商品规格手册.md` 目前未入库版本管理,本章随分支提交,并在 `CONTENT_TYPE_BY_NAME` 补显式映射(现状 fallback 到 "policy",升为显式 content_type)
- 评估集编号:`{桶首字母}{两位序号}`(A01–A10 … E01–E10);sql/ch04.sql 注释中的 "A43" 为预制 DDL 原文,不改表,以本编号规则为准

### 指标定义(实现为纯函数,单测覆盖)

检索段(四策略 × 4 可作答桶;各策略最终列表统一 Top-10:dense/bm25 直取,hybrid 融合后取,hybrid_rerank 精排后取):

| 指标 | 定义 |
|---|---|
| MRR | 每题首个 signal 命中排名的倒数均值;未命中计 0。命中判定同 ch03:chunk 的 category+section_path+questions 拼串包含 signal |
| Recall@5 | 每题 top-5 内命中 signals 数 / 该题 signals 总数,再对题均值 |
| 证据覆盖度 | 该题**全部** signals 均进 top-10 的题占比(E_multi 桶的主指标) |

生成段:

| 指标 | 定义 |
|---|---|
| 答案覆盖度 | 40 可答题中给出实质回答(非拒答标记)的比例,四策略各一值(裸问法) |
| 忠实度 Faithfulness | **只判上线管线**(改写+hybrid+rerank)答案:裁判 t=0,输入问题+证据全集+答案,出 `{verdict: faithful|hallucination, reason}`;按 4 桶报 faithful/total。判定标准:答案存在证据不支持的具体事实陈述即 hallucination,对证据的概括转述不算 |
| 库外拒答率 | D_oob 10 题中正确拒答(自评闸标记或检索闸 hint)比例 |
| KPI 四项(评估时算进产物) | 最佳整体 MRR(max 四策略);口语桶 MRR 提升(hybrid_rerank − dense @ C_colloquial);答案覆盖度(上线管线);库外拒答率(上线管线) |

### 编造个案台账写入(faith_cases,DDL 语义为准)

- 裁判判 hallucination → upsert(uk_eval_id 唯一):已存在则 answer/reason/citations 快照更新为最近一次、`seen_count+1`、`last_seen_at` 刷新;**状态为已解决/无需解决的题再次判出 → 状态退回「未解决」(复发),resolution 清空,resolved_at 保留**
- `citations` 存该轮喂给模型的 Top-K 证据全集 `[{n,chunk_id,section_path,question,answer}]`;`strategy`='hybrid_rerank';`judge_model` 记裁判模型名

### 产物 `data/rag_eval.json`(唯一真相,tmp+rename 原子写)

```json
{
  "meta": {"eval_set_count": 50, "chunk_count": 13, "embed_model": "BAAI/bge-m3",
            "rerank_model": "BAAI/bge-reranker-v2-m3", "judge_model": "…", "finished_at": "…"},
  "retrieval":  {"dense": {"A_policy": {"mrr": 0.0, "recall5": 0.0, "evidence_coverage": 0.0}, …}, …×4 策略},
  "generation": {
    "answer_coverage": {"dense": 0.0, "bm25": 0.0, "hybrid": 0.0, "hybrid_rerank": 0.0},
    "faithfulness": {"A_policy": {"faithful": 0, "total": 10}, …×4 桶},
    "oob_refusal_rate": 0.0,
    "faithfulness_cases": [{"eval_id": "B03", "bucket": "…", "query": "…", "answer": "…",
                             "reason": "…", "citations": [ … ], "judge_model": "…"}]
  },
  "kpis": {"best_mrr": …, "best_mrr_strategy": "…", "colloquial_mrr_gain": …,
            "answer_coverage": …, "oob_refusal_rate": …}
}
```

- **半份结果语义**:生成段任一异常(裁判上游挂掉等)→ `generation` 落 null,检索段与 evidence 照常写盘,日志记原因;补跑整轮即齐
- **present 语义**(API 层):文件缺失或 JSON 解析失败(半截文件)→ `{"present": false, "hint": "…eval-rag…"}`;解析成功但 `generation: null` → `present: true` + 生成段「本次未完成」

### 运行形态

- CLI:`uv run python evals/run_rag_eval.py`(= `make eval-rag`,Makefile 新增该目标);作业:`/api/jobs` name=`eval-rag` 同一入口
- 配置增量(.env.example 同步):`RERANK_MODEL=BAAI/bge-reranker-v2-m3`、`RERANK_REFUSAL_THRESHOLD=0.3`、`JUDGE_MODEL`(缺省取 `llm_model`);重排与 embed 同 base_url/key,不新增端点配置
- 规模:检索段 40 题 × 4 策略;生成段 40×4 + 50(上线管线)次生成 + 40 次裁判;LLM 调用约 300+,分钟级
- 前置:MySQL + Milvus 在线、新 schema 集合已 rebuild、EMBED/RERANK key 配置;裁判走 `judge_model`

## 9. RAG 评估 API 与页面规格(已定稿)

### API(`app/api/routes_rag_eval.py`)

| 端点 | 行为 |
|---|---|
| `GET /api/rag-eval` | 读 `data/rag_eval.json`;缺失/坏 JSON → `{"present": false, "hint": …}`;**只读产物,任何指标不在 web 层重算** |
| `GET /api/rag-eval/faith-cases?status=&page=&page_size=` | 台账分页(status 页签/未指定=全部);每条含 citations 快照 |
| `POST /api/rag-eval/faith-cases/{id}/resolve` | body `{status: "已解决"\|"无需解决", resolution: str(必填非空)}`;更新状态/resolution/resolved_at |

### 页面 `/rag-eval`(`app/static/rag_eval.html`,单文件,前端 Vibe Coding)

按用户表格七块实现:报告头(meta)/ 四 KPI / 检索质量(四策略×四桶分组柱状,MRR/Recall@5/证据覆盖度三指标切换,每图一句读图)/ 生成质量(覆盖度柱状+四桶忠实度+库外拒答率圆环)/ 完整数据(分桶汇总表,总体 MRR 最佳行底色;编造个案默认收起逐条展开)/ 编造个案台账(顶部两率+台账累计行;状态页签+分页;每条带本轮 Top-K 证据全集并标出答案引用了哪几条;已解决/无需解决按钮必填一句处置说明)/ 就地重跑(按钮+二次确认+日志窗口,轮询 /api/jobs,跑完自动重新取数)。图表零依赖手绘。

## 10. 测试 / 评估与验收映射

| 层 | 内容 | 依赖 |
|---|---|---|
| 单测 | 首尾放置纯函数;指标计算(MRR/Recall@5/证据覆盖度/覆盖度/拒答率);拒答标记检测与双闸 sink 调用;改写 JSON 解析与降级;faith_cases repo upsert 语义(新增/seen_count/复发退回/resolution 清空);JobRunner(白名单 404/串行 409/日志缓冲/失败态);产物 present/半份语义(坏 JSON→present=false);category expr 转义 | 无(fake 注入) |
| 集成 | 真 Milvus:新 schema 建集合/全字段 upsert/hybrid_search RRF/chinese BM25 对型号问法命中/category expr 过滤;SchemaMismatch fail-fast;真 MySQL:两新表 CRUD + resolve 语义;/api/jobs 端到端(注册平凡作业跑通);kb 迁移后五作业回归;SSE sources 事件与拒答落池全链路(真 LLM) | 真 MySQL + 真 Milvus(compose),连不上自动 skip |
| 评估集验证(TDD 例外) | `make eval-rag` 真跑:四策略报告出数;B_model 桶 bm25 路 MRR>0;D_oob 拒答率达标且 low_confidence_questions 有行;faith_cases 台账落行;`/rag-eval` 页面与产物数字一致 | 全链路真 key |

手动验收:make dev → 建库 rebuild → 聊天页问型号问题看角标弹层与反馈锁存 → 问库外问题看拒答 + 查池 → make eval-rag → /rag-eval 全块呈现 → 页面重跑一次。runbook 进 README ch04 段。

## 11. 风险与既决事项

- **pymilvus 3.0.2 API 形态**:hybrid_search/AnnSearchRequest/RRFRanker/Function/analyzer_params 的确切签名实现前 Context7 核实;若 AsyncMilvusClient 不支持 hybrid_search 等硬冲突 → 按工作要求停下问用户,不自行换方案
- **SiliconFlow rerank 端点形态**(`/v1/rerank` 请求/响应字段):实现前官方文档核实;超时/重试策略与 ch02 工具超时风格一致
- **chinese analyzer 对型号串的分词**:`MH-LP100` 是否切出可命中 token 直接决定验收 2;实现期用真查询验证,不达标再按 Context7 文档调 analyzer 配置(仍属 chinese analyzer 范畴内的参数,不算换方案)
- **rerank 分数分布未知**:拒答阈值 0.3 为占位,拿真实分数分布校准后定值(改的是配置默认,不是机制)
- **裁判波动**:t=0 + 明确判定标准(具体事实无证据支持才算);faithfulness_cases 进台账人工复核,裁判不是终审
- **schema 迁移是一次性破坏**:旧集合无 text 字段,ensure_collection fail-fast 提示 rebuild;文档与 runbook 写清,避免裸跑报错摸不着头脑
- **/api/jobs 迁移动了 ch03 已验收路径**:回归测试全量跟跑;kb.html 改造后手动过一遍五按钮
- **评估成本**:每轮约 300+ LLM 调用,分钟级;裁判模型可用更便宜模型(judge_model 可配)
- **ch03 挂账 #1(embedder 缓存)**:本章检索热路径每问多一次重排外呼,embedder 按实例缓存顺手做(模块级按 (base_url, api_key, model) 缓存);#2(count 窗口)顺手换 `output_fields=["count(*)"]`

## 12. 决策留痕(brainstorm 阶段用户确认记录)

| 决策点 | 结论 |
|---|---|
| 重排托管 | SiliconFlow API(用户选 A,推荐项;免本地 torch) |
| 作业运行器范围 | 新建 runner,/kb 五直调端点删除全部迁上(用户选 A;runner 名副其实) |
| 评估是否带改写 | 四策略裸问法对比,改写只进上线管线(用户选 A;隔离变量+省改写调用) |
| BM25 路查询文本 | normalized+synonyms;dense 路只用 normalized(Claude 拍板,用户未否决) |
| KPI 口语桶提升 | hybrid_rerank − dense @ C_colloquial(Claude 拍板) |
| 裁判范围 | 只判上线管线答案,四策略只评覆盖度(Claude 拍板,控成本控波动) |
| 产物路径 | data/rag_eval.json(Claude 拍板) |
| kb 直调端点 | 直接删除不留兼容期(Claude 拍板) |
| 前端图表 | 零依赖手绘 SVG/CSS(Claude 拍板) |
| 前端两页 | Vibe Coding 例外:不套 brainstorm/TDD/code review,用户描述效果迭代 |
