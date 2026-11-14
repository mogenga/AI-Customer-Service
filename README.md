# AI 客服系统

电商场景的智能客服后端 + 七个自包含网页。核心两条主线:

- **RAG 检索增强**:Milvus 稠密 + BM25 双路召回 → RRF 融合 → 交叉编码器重排 → 证据置信闸;
  四策略可对比、可评估、可重跑,答不上的问题进数据飞轮。
- **主题分类器微调**:RoBERTa-wwm-ext 全参微调 17 类多标签分类器,ONNX 轻服务旁路部署,
  把飞轮攒下的低置信度问题按主题批量归类。

外层由 FastAPI 提供 SSE 对话流,LangGraph 编排「预处理 → 意图路由 → 知识检索 / 业务 Agent /
售后子流程」,MySQL 存会话与知识,Langfuse 记录全链路 trace。

```
浏览器 ── /api/chat (SSE) ──► LangGraph
                                ├─ 指代消解 → 意图识别(八类)
                                ├─ 知识路:query_faq(hybrid + rerank)→ 证据置信闸
                                ├─ 业务路:ReAct Agent + 工具(内置 / MCP)
                                ├─ 售后路:槽位 → 订单卡片(interrupt)→ 多查询检索
                                └─ 投诉 / 闲聊 / 兜底:固定话术
                    每轮落 MySQL;Langfuse 侧一条 chat-turn trace(节点 / LLM / 工具 span)

                  ┌──────────── RAG 主线 ────────────┐
  问题 ──► 改写/扩写 ──► dense ┐                     │
                          ├─ RRF 融合 ──► 重排 ──► 证据 ──► 置信闸 ──► 回答(带角标)
           ──► BM25  ┘                               │
  低置信/零召回 ──► 低置信度池 ──► 飞轮(标准化/查重/审核)──► 知识库

                  ┌────── 分类器主线(旁路)──────┐
  低置信度池 ──► 灌池/清洗/预标/抽审 ──► 分层划分 + 训练集增强 ──► RoBERTa-wwm-ext 全参微调
                        │
        评测(每类 P/R/F1 + 混淆矩阵)──► ONNX 导出 ──► 推理服务(:8110)──► 批量归类 ──► /topics
```

---

## 快速开始

前置:Docker Desktop、[uv](https://docs.astral.sh/uv/)、一个 OpenAI 兼容模型端点、
SiliconFlow 的 embedding/rerank key(免费额度足够)。

```bash
cp .env.example .env      # 填 LLM_* 与 EMBED_API_KEY 两组 key
uv sync

# 1) MySQL 8.4 @3307 + Milvus @19530;--wait 会等到健康检查通过再返回
docker compose up -d --wait

# 2) 建表:基础 DDL 由 compose 首建卷时自动执行;其余只需灌一次
#    --force 让 MySQL 跳过「表已存在/列已存在」继续往下走,所以重复执行也安全
# PowerShell(本仓库开发机的主 shell;PowerShell 不支持 < 重定向):
Get-ChildItem sql/*.sql |
  Where-Object { $_.Name -notin @('ch02.sql','ch03.sql') } |
  ForEach-Object {
    Get-Content -Raw $_.FullName |
      docker exec -i cs-ch02-mysql mysql --force -uroot -pcs_root_2026 `
        --default-character-set=utf8mb4 ai_customer_service
  }
# Git Bash / macOS / Linux:
# for f in sql/*.sql; do
#   case "$f" in *ch02.sql|*ch03.sql) continue;; esac
#   docker exec -i cs-ch02-mysql mysql --force -uroot -pcs_root_2026 \
#     --default-character-set=utf8mb4 ai_customer_service < "$f"
# done

# 3) 建知识库(data/knowledge/*.md → MySQL → Milvus,43 块)
uv run python -m app.jobs.build_knowledge --rebuild

# 4) 起服务
uv run uvicorn app.main:app --port 8000
```

> **关于 `NO_PROXY`**:只有当系统代理(环境变量 `http_proxy` / Windows 注册表代理)指向一个
> **已失效**的代理时,httpx 才会把本机与外部请求都发给它而挂起/502,这时需要关掉代理。
> 代理正常时不用加。PowerShell 里设置环境变量是单独一句(POSIX 的 `VAR=值 命令` 写法在这里非法):
>
> ```powershell
> $env:NO_PROXY='*'; $env:no_proxy='*'   # 当前会话有效;之后直接 uv run …
> ```
>
> Git Bash / macOS / Linux 用前缀:`NO_PROXY='*' no_proxy='*' uv run …`

打开 <http://localhost:8000> 即可对话。七个页面顶栏只有「对话 / 后台」两项;进入后台后,
内页顶部有模块条一键互切:

| 页面 | 用途 |
|---|---|
| `/` | 聊天(SSE 流式、工具徽章、引用角标、订单卡片、工单预览、👍/👎) |
| `/admin` | 后台总览:知识库 / 评估 / 飞轮 / 主题 / 验收 / 观测 六模块计数 + 主题与成本速览 |
| `/kb` | 知识库录入:切块预览、手工录入、挖矿暂存、向量化、检索自测 |
| `/rag-eval` | RAG 评估报告:四策略对比、编造台账处置、就地重跑 |
| `/review` | 飞轮审核后台:待审队列(含用户原话与召回片段)、评估趋势、意图成本、Langfuse 入口 |
| `/topics` | 主题分布:17 类低置信度问题量横向条形图 + 每类样例 |
| `/acceptance` | 分类器验收:训练曲线、阈值扫描、每类 P/R/F1、混淆矩阵、错例、单句试分类 |

**可选:Langfuse 观测栈**

```bash
docker compose -f docker-compose.langfuse.yml up -d   # 六个容器,首启 2–3 分钟
```

界面 <http://localhost:3000>,无头初始化已建好账号 `admin@local.dev` / `ch09localpass`。
`.env.example` 里的 `LANGFUSE_*` 三键与之对应,取消注释即启用;不配则观测整体关闭,
聊天、检索、飞轮照常。镜像走 `docker.m.daocloud.io` 前缀(本机直连 Docker Hub 不通),
换回官方源删掉 `image:` 的前缀即可。

**可选:两个 MCP Server**(物流 @8765 / 售后 @8766,各占一个终端)

```bash
uv run python -m mcp_servers.logistics_server
uv run python -m mcp_servers.after_sales_server
```

没起时客服服务照常启动,只是清单刷新失败、那两个 Server 的工具暂时缺席。

---

## RAG:混合检索、重排与评估

### 检索链路

1. **查询归一**:指代消解把「它能退吗」补全成独立问法;售后路按订单摘要做多查询扩写
   (2–4 条侧重点不同的查询,每条独立检索后按 chunk_id 去重合并)。
2. **双路召回**:Milvus 集合为五字段 schema(id / text / sparse_vector / vector / category),
   稀疏向量由服务端 **BM25 Function** 从原始文本现场生成,稠密向量走 `BAAI/bge-m3`。
3. **融合**:两路各取候选,用 `RRFRanker(k=60)` 融合后取 top-k。
4. **重排**:`BAAI/bge-reranker-v2-m3` 交叉编码器对候选逐条打分,按分降序截断。
5. **证据整形**:按「首尾交错」顺序装进 prompt(第 1 名开头、第 2 名收尾),缓解 lost-in-the-middle;
   回答按证据序号打 [n] 角标。

四种策略保留在同一实现里,可一键切换与对比:

| 策略 | 说明 |
|---|---|
| `dense` | 仅稠密向量相似度 |
| `bm25` | 仅稀疏词面匹配 |
| `hybrid` | 双路 RRF 融合 |
| `hybrid_rerank` | 融合后用交叉编码器重排(生产策略) |

### 两道闸

- **检索工具闸**:精排 top1 低于 `RERANK_REFUSAL_THRESHOLD`(默认 0.11)即拒答并落池;
- **证据置信闸**:检索后、进 Agent 前按 `0.5·top1 + 0.25·有效证据数 + 0.25·首两名分差`
  计分,低于 `EVIDENCE_CONFIDENCE_THRESHOLD` 拒答并落池。

### 评估

评估集 `evals/rag_eval_set.jsonl` 共 75 题(A 政策 10 / B 型号 10 / C 口语 10 / E 跨文档 20 /
D 库外 10 / D_oob_hard 15)。报告按策略 × 桶给出 Recall@K、MRR、Faithfulness,并单列
「库外拒答」与编造个案台账。

```bash
uv run python evals/run_rag_eval.py            # 四策略对比(产物 data/rag_eval.json)
uv run python evals/_calibrate_evidence_confidence.py   # 置信闸阈值校准(退出码 2 = 无可信阈值)
uv run python evals/run_ch06_eval.py           # 意图识别 / 指代消解 / 查询扩写
```

报告可在 `/rag-eval` 页查看,含编造个案处置台账与就地重跑按钮;`/review` 页另有一条按轮次的
评估趋势曲线(写 `eval_runs`,下滑指标标红)。

---

## 主题分类器:数据处理、微调与部署

把飞轮攒下的低置信度问题按 17 类主题批量归类,回答「先补哪块知识」。
**实时对话主链路不调用它**,分类结果只落 `topic_classifications`,喂给 `/topics` 页。

### 类目与标注

权威类目表只有 `app/core/taxonomy.py` 一份(17 类,顺序即 label id;数据处理、预标、训练、
推理、评测、前端全部 import 它):

> 退换货、物流、尺码、发票、质量问题、运费、优惠活动、价保、支付、订单修改、
> 库存补货、商品信息、保修维修、账号、会员积分、评价、其他

标注铁律:**一句话字面提到几个诉求就打几个标签,一个不多一个不少**
(「买大了想退」→ 尺码+退换货;「这鞋买大了一码」→ 只标尺码)。近邻边界写死:
修归保修维修、退归退换货;运费管钱、物流管货;价保是补差价、优惠活动是券和满减。

### 数据流水线

```bash
# 0) 一次性:装 ML 依赖组(torch cu126 + transformers + sklearn + onnxruntime,约 4.5GB)
uv sync --group ml

# 1) 灌池:经真实 /api/chat 链路把答不上的问题喂进低置信度池(需 8000 服务在跑)
uv run python scripts/classifier/seed_pool.py --target 40

# 2) 清洗 → 预标 → 模拟补足 → 人工抽审 → 分层划分
uv run python scripts/classifier/validate_golden.py    # 30 条黄金样例,≥80% 才放行预标
uv run python scripts/classifier/build_corpus.py       # → data/classifier/corpus_*.jsonl
#   抽审:看 sample_review.md,把错标写进 data/classifier/label_overrides.jsonl 后重跑上一步
uv run python scripts/classifier/build_dataset.py      # 80/10/10 分层 + 仅训练集增强
```

- **清洗**:脱敏(手机号/单号/微信号)、精确去重、大模型只修错别字与格式;
- **预标**:大模型照 17 类术语表打多标签,越界标签丢弃,空则兜底「其他」;
- **模拟补足**:按标签计数补到每类 60 条,方言 / 错别字 / 多诉求按比例掺入,自带标签;
- **抽审**:真实池全量 + 每类模拟抽 5 条导出,人工修正落到 `label_overrides.jsonl` 可复现;
- **划分与增强**:按标签组合分层切 80/10/10,增强只扩训练集,变体撞任何原句即丢弃,
  三份文本交集为 0 是硬闸。

### 训练与评测

```bash
uv run --group ml python scripts/classifier/train.py        # 全参微调 + 验证集阈值扫描
uv run --group ml python scripts/classifier/evaluate.py     # 测试集每类 P/R/F1 + 混淆矩阵 + 错例
uv run --group ml python scripts/classifier/export_onnx.py  # ONNX 导出 + 与 torch 预测一致性校验
```

- 基座 `hfl/chinese-roberta-wwm-ext` 全参微调(BCEWithLogitsLoss,17 维 sigmoid,不用 LoRA);
- 训练中每 epoch 评验证集,`weight_decay` 正则化 + 早停(patience=2);
- 判定阈值在验证集上扫 0.30–0.70 选出,存 `threshold.json`;推理侧「过线即命中,
  全不过线取最高分兜底」,不产出空标签;
- 导出一致性:测试集全量比对 logits(容差 1e-3)与过线标签,不一致即失败;且**先写临时文件、
  校验通过才发布**,服务不会拿到未经验证的模型。

参考结果(96 条留出测试集):micro-F1 **0.9662** / macro-F1 **0.9664**,17 类逐类 P/R/F1 与
2×2 混淆矩阵齐全,判错样本单独导出供人工复核。测试集约 93% 为同源合成样本,该分数应视为
合成同分布上的表现,不等同线上泛化能力。

### 部署与旁路归类

```bash
uv run --group ml python scripts/classifier/serve.py         # :8110,只依赖 onnxruntime/tokenizers
uv run python scripts/classifier/classify_pool.py --force     # 凑够一批才归类,--force 不足也跑
```

- 推理服务为 FastAPI + onnxruntime + tokenizers,**不加载 torch/transformers**;
  `GET /healthz` 探活,`POST /classify` 入 `{"texts":[...]}` 出逐条标签与 17 类分数;
- 批量归类只捞 `topic_classifications` 未归类的池行,文本按「标准化问法 → 用户原话 → 检索问法」
  回退;服务返回条数与请求不等即失败,绝不写错位标签;
- 幂等:已归类行不再捞,`uk_question_id` 唯一键兜底,重跑不产生重复行;
- 验收页 `/acceptance` 可现场试分类、看训练曲线与混淆矩阵,数据全部来自 `data/classifier/reports/`。

产物:`data/classifier/model/`(权重 + `threshold.json`)、`data/classifier/onnx/`、
`data/classifier/checkpoints/`、语料与数据集(`corpus_*.jsonl` / `dataset/`)均不进 git;
`data/classifier/reports/`(`train_log.json` / `eval_report.{md,json}` / `error_samples.md` /
`export_report.json` / `classify_run.json`)与黄金样例、人工修正一起进 git。

---

## 配置

全部配置经 `.env`(pydantic-settings 读取),`.env.example` 按模块分组注释,照抄即可。
最常改的几项:

| 变量 | 缺省 | 说明 |
|---|---|---|
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | — | 主模型(OpenAI 兼容);切厂商只改这三行 |
| `EMBED_BASE_URL` / `EMBED_API_KEY` / `EMBED_MODEL` | SiliconFlow / `BAAI/bge-m3` | 向量化;rerank 默认同厂 `BAAI/bge-reranker-v2-m3` |
| `DB_*` | `127.0.0.1:3307` / `ai_customer_service` | MySQL |
| `MILVUS_URI` | `http://127.0.0.1:19530` | Milvus |
| `RERANK_REFUSAL_THRESHOLD` | `0.11` | 检索工具闸:精排 top1 低于此分即拒答落池 |
| `EVIDENCE_CONFIDENCE_THRESHOLD` | `0.5` | 图级证据置信闸。**尚未校准**:75 题评估集上推荐 τ=0.47,但「库外误放」与「可答误拒」两目标在该一维信号上互斥,故维持占位值;产物见 `data/evidence_confidence_calibration.json` |
| `HYBRID_CANDIDATES` | `50` | 混合检索两路各召回条数 |
| `FAQ_TOP_K` / `RERANK_TOP_K` | `10` / `5` | 召回条数 / 进入上下文与前端 sources 的证据条数 |
| `AGENT_MAX_STEPS` / `AGENT_MAX_TOKENS` | `5` / `20000` | Agent 双停止条件 |
| `MODEL_CONTEXT_WINDOW` / `MAX_*_TOKENS` | `65536` / 见注释 | 上下文预算公式的每一项,从窗口倒推 |
| `LANGFUSE_*` | 空 = 关闭 | 三键齐才启用观测 |
| `EVAL_INTERVAL_HOURS` | `0` | 评估趋势定时器;0 = 只用 `/api/jobs` 手动触发 |
| `CLASSIFIER_URL` | `http://127.0.0.1:8110` | 主题分类器推理服务地址(旁路) |

---

## API

SSE 帧(`POST /api/chat`):`meta` → `delta` / `tool` / `sources` / `reply` / `actions` /
`low_conf` / `order_options` / `ticket_preview` → `done`。`order_options` 与 `ticket_preview`
是图挂起信号,前端用 `resume` 载荷继续同一条流。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/chat` | 对话(SSE);`resume` 用于订单卡片与工单确认 |
| GET | `/api/health` | 健康检查 |
| POST | `/api/extract` | 售后描述结构化提取 |
| GET | `/api/conversations` | 会话列表(按最近活动) |
| GET | `/api/conversations/{cid}/messages` | 历史回载 |
| POST | `/api/tickets` | 建工单(前端按钮) |
| GET/POST | `/api/refunds/reasons`、`/api/refunds` | 退款原因与申请 |
| GET/POST | `/api/kb/*` | 知识库:统计、切块预览、录入、材料清单、挖矿暂存、检索自测 |
| GET/POST | `/api/jobs` | 作业:启动 / 列表 / 轮询 |
| GET | `/api/rag-eval`、`/api/rag-eval/faith-cases` | 评估报告与编造台账 |
| GET/POST | `/api/review/*` | 待审队列、详情、通过、驳回、评估轮次、意图成本、Langfuse 链接 |
| POST | `/api/feedback` | 👎 落池(从 checkpoint 回捞当轮召回片段) |
| GET | `/api/topics/distribution` | 主题分布:17 类计数 + 每类 ≤3 条样例 |
| GET | `/api/classifier/overview` | 分类器验收:四份报告 + 数据集规模(产物缺失 → present=false) |
| POST | `/api/classifier/classify` | 试分类:代理 :8110 推理服务;离线 503 |

数据类接口只在生产形态(自建数据库引擎)挂载;注入内存 store 的单测形态不挂。

**作业**(`POST /api/jobs {"name": ...}` 后轮询 `/api/jobs/{job_id}`):

| 名称 | 说明 |
|---|---|
| `build-knowledge` | 重建知识库(可带 `{"rebuild": true}`) |
| `vectorize` | 补向量化 pending 块 |
| `mine-qa` | 从历史对话挖知识进暂存表 |
| `seed-conversations` | 灌演示会话 |
| `eval-rag` | 四策略 RAG 评估(产物 `data/rag_eval.json`,分钟级) |
| `eval-trend` | 趋势评估(只跑生产策略,写 `eval_runs`,5–7 分钟) |
| `flywheel-process` | 补跑飞轮(落池已自动触发,作业做兜底) |

---

## 测试与评估

```bash
uv run pytest -q          # 945 passed;数据库没起时集成用例自动 skip
```

> ⚠️ **集成测试会清空知识库、飞轮三表与主题归类表**(`low_confidence_questions` /
> `review_queue` / `eval_runs` / `topic_classifications`)。跑完先恢复演示态再继续:
> `uv run python -m app.jobs.build_knowledge --rebuild`,再按需重跑 `classify_pool`。

各模块的标注样例 / 评估集(真模型驱动,非单测)。脚本要连外部 embedding/rerank 与模型网关,
只在系统代理失效时才需要关代理(见「注意事项」):

```bash
uv run python evals/run_rag_eval.py                     # RAG 四策略
uv run python evals/run_ch06_eval.py                    # 意图/消解/扩写
uv run python evals/run_ch07_eval.py --summary-only      # 上下文压缩与摘要
uv run python evals/run_ch08_intent_eval.py             # 工单意图
uv run python evals/_calibrate_evidence_confidence.py   # 置信闸校准(退出码 2 = 无可信阈值)
uv run python scripts/verify_flywheel_prompts.py        # 飞轮 prompt 标注样例
uv run python scripts/classifier/validate_golden.py     # 分类器预标黄金样例
uv run python scripts/langfuse_intent_cost.py --days 1  # 按意图 token 账
```

---

## 注意事项

- **Windows Git Bash 传中文 body**:mingw curl 会做 argv 编码转换导致 400。把 body 写进
  文件再发(`--data-binary @body.json`),或改用 PowerShell / cmd 的 curl.exe;URL 里的中文
  参数(如 `?status=待审`)要 percent-encode。
- **代理**:系统代理(环境变量 `http_proxy` / Windows 注册表代理)**失效**时,httpx 会把本机
  与外部请求都发给它,表现为 502 或 localhost 挂起。诊断:`uv run python -c "import httpx;
  print(httpx.Client()._mounts)"`——有挂载说明代理生效;`ProxyOverride` 含 `localhost`/`127.*`
  时本机请求本就不走代理。确认要关时:
  PowerShell `$env:NO_PROXY='*'; $env:no_proxy='*'`(单独一句,不能写成 `VAR=值 命令`),
  Git Bash / Linux 用前缀 `NO_PROXY='*' no_proxy='*' uv run …`;curl 加 `--noproxy '*'`。
- **控制台中文**:`PYTHONIOENCODING=utf-8`。
- **Langfuse 4.x 是 events-only**:`/api/public/traces` 与 `/observations` 不可用;查 trace
  用 v2 Metrics API 或 ClickHouse,`scripts/langfuse_intent_cost.py` 已封装。
- **建表位置**:compose 的 initdb 只自动执行两个基础 DDL,其余 DDL 手工灌一次(见快速开始)。
  存量卷不会重跑 initdb。
- **下载基座模型走镜像**:huggingface.co 直连超时,脚本默认 `HF_ENDPOINT=https://hf-mirror.com`;
  若权重卡在 0 字节,加 `HF_HUB_DISABLE_XET=1`(Xet 后端在镜像站上会挂)。
- **训练显存**:RTX 4060 Laptop 8GB 上 batch 16 / max_len 128 可跑满 8 epoch;显存不足时
  降到 8 并开 `gradient_accumulation_steps=2`(有效 batch 不变)。
- **Milvus 写入必须 upsert**:insert 会产生重复行,向量化作业的「中断重跑」幂等依赖覆盖语义。

## 目录

```
app/
  api/          路由(chat / kb / review / topics / classifier / feedback / jobs / …)
  graph/        LangGraph:builder(拓扑)、nodes(各节点)、prompts、state
  knowledge/    切块、embedding、Milvus 双路检索、RRF 融合、重排、改写/扩写
  tools/        工具注册与执行引擎、内置插件、MCP 客户端
  services/     会话存储、上下文组装/预算、飞轮、低置信度落池、置信度
  repositories/ 各表的数据访问
  jobs/         建库、向量化、挖矿、评估趋势
  core/         配置、模型工厂、作业运行器、可观测、主题类目表(taxonomy)
  static/       七个页面(单文件、无外部依赖)
evals/          评估脚本与评估集
mcp_servers/    物流 / 售后两个 MCP Server
sql/            建表 DDL(基础表与各功能表分文件;主题归类表见 topics.sql)
scripts/        演示与取证脚本;classifier/ 下是灌池/语料/训练/评测/导出/服务流水线
tests/          pytest(集成用例需真 MySQL/Milvus)
docs/           设计文档与历史评审记录
dev-notes/      开发过程留痕
data/           知识源文件与评估/校准产物(classifier/ 下模型/ONNX/语料/数据集不进 git,报告与黄金样例进 git)
```
