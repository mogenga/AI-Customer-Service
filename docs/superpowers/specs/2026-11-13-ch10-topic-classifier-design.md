# ch10 模型微调:多标签主题分类器(RoBERTa-wwm-ext 全参微调)· 设计文档

> 2026-11-13 · brainstorm 定稿待批。上游需求:用户需求书(6 项功能需求 + 技术栈 + 本章不做 + 验收 3 条 + 工作要求 5 条),
> `sql/ch10.sql` 已给出 `topic_classifications` DDL。结构沿用前九章 spec:目标 / 方案取舍 / 决策记录 / 架构与数据流 / 各面契约 / 模块布局 / 测试与验收映射 / 风险。

## 1. 目标与非目标

**目标**——把飞轮攒下的低置信度问题按主题批量归类,让「先补哪块知识」有数可依:

1. **权威类目表**:全系统唯一一份 17 类术语表(退换货、物流、尺码、发票、质量问题、运费、优惠活动、价保、支付、订单修改、库存补货、商品信息、保修维修、账号、会员积分、评价、其他),每类一句边界说明;近邻边界写死(修归保修维修、退归退换货;运费管钱、物流管货;价保是补差价、优惠活动是券和满减)。数据处理、预标、训练、推理、评测、前端共用这一个模块。
2. **数据处理四步**:清洗(脱敏、修错别字与格式)→ 归并术语表 + 大模型预标 + 人工抽审 → 按标签组合分层抽样 80/10/10 → 数据增强(同义词替换、句式微调,只扩训练集)。语料优先从低置信度问题池捞真实问题,不够由大模型照术语表造模拟问题补足。
3. **标注铁律**:多标签,一句话字面提到几个诉求就打几个标签,一个不多一个不少;不脑补类目关联。
4. **训练**:`hfl/chinese-roberta-wwm-ext` 全参微调,`multi_label_classification`(BCEWithLogitsLoss),验证集盯 micro-F1,`weight_decay` 正则化 + `EarlyStoppingCallback` 防过拟合。不用 LoRA。
5. **评测**:留出测试集上按类目算 P/R/F1,配每类目 2×2 混淆矩阵;自动指标之外导出判错样本供人工复核。
6. **旁路部署**:导出 ONNX,独立推理服务(不依赖 torch);`classify_pool` 按批调服务,结果写 `topic_classifications`(关联问题、多标签 labels、归类时间),喂给飞轮后台看主题分布。实时对话主链路不调它。
7. **前端**:`/topics` 主题分布页,17 类问题量横向条形图,哪类堆得多一眼看出;四个既有页面导航加入口。

**非目标**(本章不做):

- LoRA / QLoRA(大模型 PEFT 手段,本章 102M 全参足够);
- embedding 微调、意图识别微调(ch06 意图是会话维度,与本章单句主题是两件事);
- 实时对话主链路接入分类器;
- 类目表治理后台(术语表以 `app/core/taxonomy.py` 代码为准);
- 多用户 / 鉴权 / 操作审计(本地开发后台单人使用);
- `classify-pool` 作业化进 `/api/jobs`(依赖独立推理服务进程,CLI 报错更直白);
- 验收页 / 阈值重演页 / 类目问题列表页(需求只要求主题分布页;分布页每类附 3 条样例问题)。

## 2. 现状与约束(已核查)

| 事实 | 数值 / 结论 | 对设计的影响 |
|---|---|---|
| 低置信度问题池 | 1 条(`self_check`);`review_queue` 1 条 | 先灌池到几十条,否则验收 2 无从谈起(用户已选「a,先把池子喂到几十条」) |
| 会话存量 | 2304 段会话、1757 条用户消息(去重 133 句) | 不拿来当语料:需求指定从池里捞;灌池脚本负责造真实落池记录 |
| 知识库 | 4 篇文档、43 块 | 灌池问题要故意问库里没有的政策/细节,才落得进池 |
| GPU | RTX 4060 Laptop 8GB,CUDA UMD 13.4 | 全参微调 102M 模型、batch 16、max_len 128 足够;不需要梯度累积 |
| 磁盘 | E 盘剩 55G | 模型 400MB + ONNX 400MB + checkpoint 少量,充裕 |
| 网络 | huggingface.co 直连超时;hf-mirror.com 实测 200,权重可下(已实测前 84MB 稳定);PyPI 与 download.pytorch.org 可达 | 脚本默认 `HF_ENDPOINT=https://hf-mirror.com`,可用环境变量覆盖 |
| uv 组作用域索引 | 实测 `[tool.uv.sources] torch = [{index="pytorch-cu126", group="ml"}]` 在 uv 0.11.3 锁定 `torch 2.9.1+cu126` | ML 重依赖走独立依赖组,主依赖与日常 `uv run pytest` 不变重 |
| 依赖版本(2026-11-13 PyPI) | transformers 5.22.2、torch 2.9.1+cu126、scikit-learn 1.9.1、onnxruntime 1.31.1、tokenizers 0.23.3 | `Trainer` 用 v5 参数名:`eval_strategy`、`processing_class`(已用 Context7 核对) |
| 同仓参考实现 | `example/python` 带同章参考代码(术语表 / 流水线 / 训练 / ONNX / 旁路) | 只作对照,接口与结构按本仓惯例重写 |

## 3. 方案取舍

**取舍一:ML 依赖与运行形态(用户拍板「按推荐」= 甲)**

- **甲(选定):独立 uv 依赖组 `ml` + 脚本流水线 + ONNX 轻推理服务。** 重依赖(torch / transformers / accelerate / scikit-learn / onnx / onnxruntime / tokenizers)只进 `[dependency-groups] ml`,torch 经 `tool.uv.sources` 的组作用域选 cu126 索引;日常 `uv sync` / `uv run pytest` 不装 Torch。流水线每步落盘可复查;推理服务只带 onnxruntime + tokenizers,不背 torch。
  代价:多一步 ONNX 导出与一致性校验;模型产物约 800MB 不入 git。
- **乙:推理服务直接用 transformers + PyTorch 权重。** 省掉 ONNX 导出与一致性校验,但服务进程背 2GB+ torch、冷启动慢、CPU 推理更慢,且失去「线上引擎与训练框架预测一致」的硬校验。
- **丙:训练放独立 venv / 独立目录,只把 ONNX 与服务落回本仓。** 环境彻底隔离,但两套依赖人肉对齐、复现与交接更脆;本机磁盘与 uv 组已够隔离,不必要。

**取舍二:真实语料怎么攒(用户拍板 a)**

- **a(选定):写灌池脚本,经真实 `/api/chat` 链路喂几十条答不上的问题。** 每条都过检索闸/自检闸,池里落的是系统真实判定的低置信问题;可复跑、可覆盖 17 类、可当本章演示命令。
  代价:问题文本是预写的,不是线上自然流量;评测报告注明语料构成。
- **b:从 `messages` 挖用户原话当真实语料。** 量大但不是「低置信度问题」,与需求措辞和表 FK 都不一致。
- **c:认了池里 1 条,语料几乎全模拟。** 验收 2 退化成「拿 1 条真实问题跑归类」,不成立。

**取舍三:推理部署形态(用户拍板甲,同取舍一)**

- **甲(选定):ONNX 导出 + FastAPI + onnxruntime + tokenizers 独立服务(:8110)。** 轻运行时、CPU 推理快、与训练框架解耦;导出后跑测试集一致性校验,不一致即失败。
- **乙:transformers 直接服务 PyTorch 权重。** 部署简单但运行时重,且没有一致性闸。

**取舍四:`classify-pool` 触发方式(用户拍板「按推荐」)**

- **甲(选定):CLI 脚本。** 依赖外部推理服务进程,失败原因(服务没起 / 批次不足 / 服务返回条数不对)在终端一眼可见;默认 `--min-batch 10`,不足提示不跑,`--force` 强跑。
- **乙:挂进 `/api/jobs` 作业白名单。** 页面可触发,但会把「上游服务没起」混进作业失败日志,演示时不如 CLI 直白。

## 4. 决策记录

**D1 权威类目表单源**
`app/core/taxonomy.py` 定义 `TopicClass(name, boundary, examples)`、`TOPIC_CLASSES`(17 个,顺序即 label id)、`TOPIC_NAMES`、`LABEL2ID` / `ID2LABEL`、`NUM_CLASSES`、`terminology_table()`(预标/造数 prompt 用的文本)。任何地方不得手抄类目名;测试钉死 17 类唯一、边界说明非空、顺序。

**D2 灌池走真实链路**
`scripts/ch10/seed_pool.py`:17 类覆盖的候选问题表(约 50–60 条,含方言、错别字、多诉求句;刻意问知识库没有的政策细节),逐条向 `POST /api/chat` 发新会话(`user_id=ch10-seed`),解析 SSE 直到 `done`;每条发完按 `conversation_id` 查 `low_confidence_questions`,报告「落池 / 未落池」与原因;目标池内 ≥ 40 条真实问题(去重前),未达标就补问题再跑。脚本幂等性:重复跑会新增会话与池行,不删旧行;需要重置由人工清 `user_id LIKE 'ch10-seed%'` 的会话(fail-safe,不在脚本里删库)。

**D3 归类文本取值**
`COALESCE(review_queue.normalized_question, low_confidence_questions.original_question, raw_question)`:已归并的行用标准化问法,未归并用用户原话,再退回检索问法。`classify_run.json` 记录本轮聚合结果 `{ran_at, status, pending, written, counts, skipped}`(`counts` 是本次模型输出按类目的计数,非逐条问题明细),作为每轮归类的审计快照。

**D4 语料四步与规模**
流水线:`corpus_raw.jsonl`(捞池)→ `corpus_clean.jsonl`(脱敏 + 去重 + LLM 修错别字/格式,再 dedupe)→ `corpus_labeled.jsonl`(真实问题预标 + 模拟补足)→ `dataset/{train,val,test}.jsonl`。
`TARGET_PER_CLASS = 60`(按标签计,多标签样本给每个命中类目都记数),预计总量 ≈ 1000–1100 条;真实池样本全量保留。模拟问题自带标签,刁钻配比:方言约 15%、错别字约 10%、多诉求多标签约 15%;生成结果按类目校验,缺主标签则补上,超界标签丢弃。所有数字都是模块常量,可调。

**D5 预标与人工抽审**
预标 prompt 写死字面铁律 + 近邻边界 + 方言/错别字看穿规则,结构化输出 `{"labels": [...]}`;标签必须在 `LABEL2ID` 内,空则兜底「其他」。
**黄金样例闸(替代 TDD 的验证步)**:手写 30 条黄金样例(`data/ch10/golden_samples.jsonl`,覆盖多标签、方言、错别字、近邻类目),预标 prompt 逐条比对,通过率 ≥ 80% 才放行批量预标;不达标改 prompt 重跑。
**人工抽审**:预标完导出 `data/ch10/sample_review.md`(真实池全量 + 每类模拟抽 5 条),交给用户在对话里指出错标;修正写进 `data/ch10/label_overrides.jsonl`(text → labels),`build_dataset` 按 text 覆盖,管线可重跑不丢人工修正。抽审记录写 `dev-notes/ch10.md`。

**D6 分层划分与增强**
`split_dataset` 按标签组合分层(组合 <10 条并进其 label id 最小标签的单标签层;层内 <3 条全给训练),80/10/10,`seed=42`,保证每类在三份里按比例出现。增强只扩训练集:每条训练样本 LLM 改写 1 个变体(同义词替换、句式微调),不改原意、标签继承;变体撞上任何原句(含验证/测试)即丢弃。划分后自检三份文本交集为 0(硬闸,泄漏即失败)。

**D7 训练**
`Trainer` + `problem_type="multi_label_classification"`,17 维 sigmoid;全参更新。`lr=2e-5`、`per_device_train_batch_size=16`、`max_length=128`、`num_train_epochs=8`、`weight_decay=0.01`、`eval_strategy="epoch"`、`save_strategy="epoch"`、`load_best_model_at_end=True`、`metric_for_best_model="micro_f1"`、`save_total_limit=2`、`EarlyStoppingCallback(early_stopping_patience=2)`、`seed=42`。训练日志逐 epoch 落 `data/ch10/reports/train_log.json`(loss、val micro/macro-F1、早停轮次)。

**D8 判定阈值**
训完在验证集上扫全局阈值 0.30–0.70 步进 0.05,取 micro-F1 最高(严格更高才换,平手取更小阈值);存 `data/ch10/model/threshold.json`(`{"threshold", "val_micro_f1"}`)。推理侧 `apply_threshold`:过线即命中;**某行全不过线取最高分兜底**,不产出空标签。`evaluate` 与 `serve` 共用这一个纯函数,行为不分叉。

**D9 评测**
留出测试集:每类 P/R/F1 + support,外加 micro/macro;`sklearn.metrics.multilabel_confusion_matrix` 出每类 2×2 混淆矩阵。判错样本导 `data/ch10/reports/error_samples.md`(句子 / 标准 / 预测 / 漏打 / 多打),标出错误方向;人工复核结论写报告与 dev-notes。产物一式两份:`eval_report.md`(人读)与 `eval_report.json`(给页面/后续章节读),同一次评测同一份数。

**D10 ONNX 导出**
`torch.onnx.export(..., dynamo=False, opset_version=17, dynamic_axes=批次/序列变长)`(torch 2.9 默认 dynamo=True,对 HF 模型走 TorchScript 导出器更稳,已用 Context7 核对);导出后**重新加载** torch 参照模型(避免 tracing 污染进程内模型),与 onnxruntime 在测试集上逐批比对 logits(容差 1e-3)与过线标签,不一致即 `SystemExit`。产物 `data/ch10/onnx/{model.onnx, tokenizer.json, threshold.json}`。

**D11 推理服务**
FastAPI + onnxruntime + tokenizers(`scripts/ch10/serve.py`),**不 import torch / transformers**;监听 `127.0.0.1:8110`。`GET /healthz` → `{"ok": true}`;`POST /classify` 入 `{"texts": [...]}`,出 `{"results": [{"labels": [...], "scores": {类目: 分数}}]}`,空输入回空结果。tokenizer 截断/填充到 128,`type_ids` 作 `token_type_ids` 输入;标签用 `TOPIC_NAMES`。模型文件缺失时启动即报清晰错误。

**D12 旁路批处理**
`scripts/ch10/classify_pool.py`:`LEFT JOIN topic_classifications` 捞未归类池行(文本按 D3),不足 `--min-batch`(默认 10)且无 `--force` 则提示不跑;一次 POST 批量打分;`zip(..., strict=True)` 校验条数,不等即失败(错位标签写库会被唯一键永久固化);单事务写入 `topic_classifications`;唯一键 `uk_question_id` 保证重跑不重复。每次跑写 `data/ch10/reports/classify_run.json`(status / pending / written / 各类计数),第二遍 `status=empty` 即幂等实证。

**D13 主题分布 API**
`GET /api/topics/distribution`(只读,生产形态挂载):
```json
{"total": 42, "latest_classified_at": "2026-11-13T12:00:00",
 "classes": [{"name": "退换货", "count": 9, "samples": ["...", "...", "..."]}, ...]}
```
17 项按 `TOPIC_NAMES` 顺序;`samples` 每类至多 3 条、按文本去重(同一标准化问法对应多行时只留一条);`count` 按归类行计,多标签问题在它命中的每个类目下都计数。聚合在 Python 侧做(数据量百级),不依赖 MySQL JSON 函数。无数据时各项 count=0、total=0、`latest_classified_at=null`,页面显示空态。

**D14 前端页**
`/topics` 独立页,沿用像素风令牌(奶油纸底 + 墨线硬阴影 + 等宽字),纯 HTML/CSS 横向条形图,不引外部图表库;按数量降序排,第一名高亮;每类附 3 条样例。四个既有页面(`/`、`/kb`、`/rag-eval`、`/review`)导航加「主题」一项并高亮当前页。**前端走 Vibe Coding:用户描述效果、直接改,不套 brainstorm / TDD / code review。**

**D15 依赖与镜像**
`pyproject.toml` 增:
```toml
[dependency-groups]
ml = ["torch>=2.9,<2.10", "transformers>=5.22", "accelerate>=1.15",
      "scikit-learn>=1.9", "onnx>=1.23", "onnxruntime>=1.31",
      "tokenizers>=0.23", "numpy>=2.4"]  # (2.5 需 Python≥3.12,项目承诺 ≥3.11)

[tool.uv.sources]
torch = [{ index = "pytorch-cu126", group = "ml" }]

[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true
```
主 `dependencies` 零改动。ML 脚本统一 `uv run --group ml python ...`;未装组时 import 失败信息直接指向该命令。训练/导出脚本 `os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")`,可用环境变量覆盖。

**D16 测试与验证分工**
- **TDD(纯代码)**:taxonomy 单源与 17 类钉死、脱敏/去重/分层划分、阈值应用与兜底、ORM 对齐 DDL、topics API 聚合、classify_pool 的映射/条数校验/幂等写库。
- **标注样例 / 评估集验证(替代 TDD)**:预标 prompt → 黄金样例 ≥80%;清洗 → 抽样对照;模拟造数 → 进人工抽审;训练 → 验证集分数曲线 + 早停记录;ONNX → 与 torch 预测一致性;评测 → 测试集报告。
- 每任务跑全量 `uv run pytest -q` 零回归;集成测试会清飞轮表,跑完按项目记忆 `build_knowledge --rebuild` 恢复 43:43。
- **既有集成 fixture 的清理顺序**:`topic_classifications` 新增了到 `low_confidence_questions` 的外键,现有五个会 `DELETE FROM low_confidence_questions` 的 fixture(ch09_repos / feedback_api / flywheel / low_confidence_repo / review_api)必须先 `DELETE FROM topic_classifications`,否则外键约束报错。属实现细节,计划里逐文件改。
- **阈值扫描口径**(builder 裁定):`train.py` 的验证集扫描直接按 `probs >= t` 算 micro-F1,不套 `apply_threshold` 的空标签兜底——兜底会虚抬低阈值段的分数,扫描要的是原始判别力;兜底只作用于最终推理(`evaluate` / `serve` 共用那一个函数)。

## 5. 架构与数据流

```
                 ┌────────────── 灌池(一次性,scripts/ch10/seed_pool.py)──────────────┐
                 │  预写问题 → POST /api/chat(新会话)→ 检索闸/自检闸 → 低置信度池        │
                 └───────────────────────────────┬──────────────────────────────────────┘
                                                 ▼
low_confidence_questions ──(捞取+清洗+预标+模拟补足)──► data/ch10/corpus_labeled.jsonl
                                                 │
                          人工抽审 ◄── sample_review.md ──┘
                                                 ▼
                          80/10/10 分层划分 + 训练集增强 → dataset/{train,val,test}.jsonl
                                                 ▼
                       RoBERTa-wwm-ext 全参微调(验证集盯分 + 正则化 + 早停)
                                   │                              │
                              验证集扫阈值                   留出测试集评测
                                   │                     P/R/F1 + 混淆矩阵 + 错例
                                   ▼                              │
                          data/ch10/model ──► ONNX 导出(一致性校验)──► :8110 推理服务
                                                                      │
                                                    classify_pool(批量、幂等)◄──┘
                                                                      ▼
                                                    topic_classifications
                                                                      ▼
                                              GET /api/topics/distribution → /topics 页
```

实时对话主链路(聊天 SSE)与分类器完全解耦:主链路不调用 :8110,分类结果也不回写对话。

## 6. 各面契约

### 6.1 `app/core/taxonomy.py`

```python
@dataclass(frozen=True)
class TopicClass:
    name: str
    boundary: str          # 一句边界说明
    examples: tuple[str, ...]

TOPIC_CLASSES: tuple[TopicClass, ...]   # 17 个,顺序即 label id
TOPIC_NAMES: tuple[str, ...]
LABEL2ID: dict[str, int]; ID2LABEL: dict[int, str]; NUM_CLASSES: int
def terminology_table() -> str          # 预标/造数 prompt 用
```

17 类按需求书顺序:退换货、物流、尺码、发票、质量问题、运费、优惠活动、价保、支付、订单修改、库存补货、商品信息、保修维修、账号、会员积分、评价、其他。边界说明逐条写近邻口径。

### 6.2 ORM 与仓储

`TopicClassificationORM`(`app/db/models.py`,严格对齐 `sql/ch10.sql`):
`id BIGINT UNSIGNED PK`、`question_id BIGINT UNSIGNED NOT NULL UNIQUE(FK→low_confidence_questions.id)`、`labels JSON NOT NULL`、`classified_at DATETIME server_default=now()`。

`app/repositories/topic_classifications.py`:
- `insert_many(rows: list[dict]) -> int` —— `[{question_id, labels}]`,单事务提交,返回写入条数;
- `list_unclassified(limit: int) -> list[dict]` —— `[{question_id, text}]`,文本按 D3,按 `question_id` 升序;
- `list_all_with_text() -> list[dict]` —— `[{question_id, labels, text, classified_at}]`,供分布聚合;
- `count() -> int` / `latest_classified_at() -> datetime | None`。

### 6.3 HTTP

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/topics/distribution` | D13 契约;生产形态挂载,InMemory 单测形态不挂 |
| GET | `/topics` | 静态页(任何形态都挂,数据接口缺失时页面显示空态) |
| GET | `http://127.0.0.1:8110/healthz` | 分类器探活 |
| POST | `http://127.0.0.1:8110/classify` | `{"texts": [...]}` → `{"results": [...]}` |

### 6.4 脚本与产物

| 脚本(`uv run --group ml python ...`;纯 DB/HTTP 的步骤不需要 ml 组) | 产物 |
|---|---|
| `scripts/ch10/seed_pool.py` | 池内新增若干真实低置信问题;终端报告落池率 |
| `scripts/ch10/validate_golden.py` | 黄金样例通过率;退出码 0/1 |
| `scripts/ch10/build_corpus.py` | `data/ch10/corpus_{raw,clean,labeled}.jsonl`、`sample_review.md` |
| `scripts/ch10/build_dataset.py` | `data/ch10/dataset/{train,val,test}.jsonl`、泄漏自检通过 |
| `scripts/ch10/train.py` | `data/ch10/model/`(权重 + tokenizer + threshold.json)、`reports/train_log.json` |
| `scripts/ch10/evaluate.py` | `data/ch10/reports/eval_report.{md,json}`、`error_samples.md` |
| `scripts/ch10/export_onnx.py` | `data/ch10/onnx/`、`reports/export_report.json` |
| `scripts/ch10/serve.py` | :8110 推理服务 |
| `scripts/ch10/classify_pool.py` | `topic_classifications` 新行、`reports/classify_run.json` |

共享模块:`corpus_lib.py`(desensitize / dedupe / split_dataset)、`prelabel.py`(prompt + 批量预标)、`inference_lib.py`(apply_threshold)。

数据/模型产物入 git 规则:`.gitignore` 加 `/data/ch10/model/`、`/data/ch10/onnx/`、`/data/ch10/checkpoints/`、`/data/ch10/corpus_*.jsonl`、`/data/ch10/dataset/`;`golden_samples.jsonl`、`label_overrides.jsonl`、`reports/` 进 git。

## 7. 模块布局

```
app/core/taxonomy.py                         # 新增:17 类权威表
app/db/models.py                             # 改:TopicClassificationORM
app/repositories/topic_classifications.py    # 新增
app/api/routes_topics.py                     # 新增:/api/topics/distribution
app/main.py                                  # 改:生产形态挂路由 + /topics 页面路由
app/static/topics.html                       # 新增
app/static/{index,kb,rag_eval,review}.html   # 改:导航加「主题」
scripts/ch10/                                # 新增:seed_pool / build_corpus / prelabel /
                                             #   corpus_lib / build_dataset / train / evaluate /
                                             #   export_onnx / serve / inference_lib / classify_pool /
                                             #   validate_golden
tests/test_taxonomy.py                       # 新增
tests/test_ch10_corpus_lib.py                # 新增
tests/test_ch10_inference_lib.py             # 新增
tests/test_ch10_topics_repo.py               # 新增(集成)
tests/test_ch10_topics_api.py                # 新增(集成)
tests/test_ch10_classify_pool.py             # 新增(fake client + 集成写库)
data/ch10/                                   # 运行期产物
dev-notes/ch10.md                            # 过程留痕
README.md                                    # 改:ch10 使用说明
```

## 8. 测试与验收映射

| 验收标准 | 怎么验 |
|---|---|
| 1. 测试集各类目 F1 和混淆矩阵报告能跑出来 | `uv run --group ml python scripts/ch10/evaluate.py` 产出 `eval_report.md/json`,每类 P/R/F1 + 2×2 混淆矩阵;报告数字与训练日志同源 |
| 2. 拿一批攒下的真实问题跑归类,后台主题分布页能看到各类目统计 | 先 `seed_pool.py` 把池喂到 ≥40 条;`classify_pool.py` 写表;`/topics` 页与 `/api/topics/distribution` 显示 17 类计数;第二遍 classify 报告 `status=empty` |
| 3. 「买大了想退」多诉求句同时命中多个类目 | 该句进测试集/外加单句试跑:`POST :8110/classify` 返回含「尺码」「退换货」;评测报告可查 |

**Review Focus**

1. **推理服务不在线**:`classify_pool` 必须清晰失败(非零退出),不写半批;`/topics` 页、`/api/topics/distribution` 与聊天主链路完全不受影响。
2. **服务返回条数与请求不等**:`strict=True` 当场炸,绝不写错位标签。
3. **重跑 classify_pool**:已归类行不再捞,唯一键兜底,不产生重复行。
4. **ONNX 与 torch 预测不一致**:导出脚本失败并落 `export_report.json`,不把不一致模型拿去服务。
5. **池行缺文本 / 未归并**:按 D3 回退;三者全空的行跳过并在 `classify_run.json` 记 skipped,不把空串喂模型。
6. **数据集泄漏**:训练/验证/测试文本交集必须为 0,`build_dataset` 硬闸失败即停。
7. **类目名漂移**:`taxonomy.py` 单源 + 测试钉死 17 类;服务、API、页面全部从该模块取,不手抄。

## 9. 风险与对策

- **真实语料占比低**:灌池后真实问题约 40–60 条,模拟补足到每类 60 条,真实占比约 5–8%。对策:真实样本全量进人工抽审;报告注明语料构成与真实样本数;后续线上问题攒多了可增量重训。效果不行,先回头搞数据。
- **灌池问题被路由到业务路**:物流/订单类问法可能进 Agent 而不是检索闸,不落池。对策:灌池问题优先写成政策/商品/售后政策口径;脚本报告未落池条目与原因,按结果补问题迭代,不硬凑。
- **预标噪声**:同一说法标出不同组合是第一版翻车主因。对策:黄金样例闸 + prompt 写死字面铁律与近邻边界 + 人工抽审 + overrides 落盘。
- **本地模型吞吐**:模拟造数约 50–60 次批量调用(每次 20 条),本地网关单次数十秒,预计 30–60 分钟。对策:小批多次、失败重试、断点可重跑(每类补足逻辑按已有计数)。
- **训练环境**:CUDA 版本与驱动需匹配(2.9.1+cu126 / 驱动 13.4 向后兼容);Windows 上 `num_workers=0` 由 Trainer 缺省处理。首次下载权重约 400MB,镜像不稳时重试或改 HF_ENDPOINT。
- **测试清表**:集成测试会清空飞轮表(既有约定)。对策:跑完 `build_knowledge --rebuild` 恢复知识库;池数据只有演示价值,重灌即可。

## 10. 交付物

- 功能演示命令:`seed_pool.py` → 流水线四步 → `train.py` → `evaluate.py` → `export_onnx.py` → `serve.py` → `classify_pool.py` → 打开发布页 `/topics`。
- 测试结果:全量 pytest 输出 + 黄金样例通过率 + 测试集评测报告 + ONNX 一致性报告。
- 过程留痕:`dev-notes/ch10.md`(每阶段四样:用户原话 / 关键产出 / 拒绝或纠偏 / 翻车与返工)。
