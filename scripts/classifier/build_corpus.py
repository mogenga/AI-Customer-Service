# scripts/classifier/build_corpus.py
"""语料流水线:捞取 → 清洗 → 预标 → 模拟补足 → 抽审导出。

用法: NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python scripts/classifier/build_corpus.py
前置: MySQL 可用(ch02 池表有低置信问题);本地模型网关(LLM_BASE_URL,默认 127.0.0.1:8788)
      可用;Task 6 的黄金样例闸已通过,预标 prompt 口径稳定。
退出码: 0 = 四份产物落盘、每个类目的标签计数 ≥ TARGET_PER_CLASS,且模拟样本提到本店
        猫用品的比例 ≥ DOMAIN_MIN_SHARE;
        1 = 类目不足或域漂移(打印缺口/比例;不拿重复样本凑数)。

流程与口径:
1. `TopicClassificationsRepo.list_unclassified(limit=1000)` 取池文本 → corpus_raw.jsonl
   (`{"text","labels":[],"origin":"pool"}`,未标注阶段 labels 为空)。
2. 清洗:脱敏 → 精确去重 → LLM 只修错别字/格式(失败保留原文)→ 再去重 → corpus_clean.jsonl。
   真实池样本除精确重复外全部保留,不因「看着太像」丢样本。
3. 预标:复用 `prelabel_batch`(hy3 必须 tool_choice="required")→ corpus_labeled.jsonl。
4. 模拟补足:按标签出现次数计数(多标签样本对每个标签各计一次),每类补到 60;
   每批 ≤SIM_BATCH 条,单批失败重试 ≤5 次,仍失败则如实记缺口并继续下一类。
   模拟样本自带标签,落盘前**只校验不硬塞**:空文本/越界标签丢弃;模型没给任何有效标签时
   才补目标类目;模型给了标签但不含目标类目 → 整条丢弃(不把错的题塞进对的类目);
   「其他」批次不要求多诉求,样本里「其他」与真实类目同现时丢「其他」保留真实类目。
   **店铺口径**:本店是猫用品专营「喵喵优选」(经营范围见 data/knowledge/),SIM_PROMPT
   钉死商品范围;跑完按 `CAT_PRODUCT_TERMS`(宽口径:知识库六 SKU + 常见猫商品词 +
   泛称「猫」「喵」)量「模拟样本提到猫用品的比例」,低于 `DOMAIN_MIN_SHARE` 按域漂移失败
   退出——防止重新漂回通用电商(第一版就是这么漂的)。抽审头部同时给两个窄口径计数
   (`_narrow_domain_shares`),让读者知道门槛判的是「任何猫用品信号」而非「仅知识库 SKU」。
5. 抽审:sample_review.md = 真实池全量(清洗+预标后)+ 每类模拟抽 5 条(seed=42),
   格式「问题 → 标签」;头部带语料指纹(排序文本 SHA-256 前 12 位),指纹对不上即过期抽审。
   文件只导出待审样本,**用户未审 ≠ 已通过**。
6. 人工修正入口:`data/classifier/label_overrides.jsonl` 存在时,按 `text` 精确覆盖标签
   (越界标签丢弃),覆盖后的标签参与模拟补足的计数;在落盘前生效。

重跑安全:四份产物一律原子覆盖写(`.tmp` + `replace`),不追加;重跑即全量重建。
所有产物 `ensure_ascii=False`,语料一行一条 JSON。
产物 jsonl 与 sample_review.md 属运行期数据(.gitignore),只有脚本与 dev-notes 入库。
"""
import asyncio
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# 脚本在 scripts/classifier/ 下直接运行时 sys.path[0] 是 scripts/classifier/,手动把仓库根加进来
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.config import get_settings  # noqa: E402
from app.core.llm import get_chat_model  # noqa: E402
from app.core.taxonomy import TOPIC_NAMES, terminology_table  # noqa: E402
from app.db.engine import create_db_engine, create_session_factory  # noqa: E402
from app.repositories.topic_classifications import TopicClassificationsRepo  # noqa: E402
from scripts.classifier.corpus_lib import dedupe, desensitize  # noqa: E402
from scripts.classifier.prelabel import prelabel_batch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data/classifier"
RAW_PATH = DATA_DIR / "corpus_raw.jsonl"
CLEAN_PATH = DATA_DIR / "corpus_clean.jsonl"
LABELED_PATH = DATA_DIR / "corpus_labeled.jsonl"
REVIEW_PATH = DATA_DIR / "sample_review.md"
OVERRIDES_PATH = DATA_DIR / "label_overrides.jsonl"

TARGET_PER_CLASS = 60     # 每类标签出现次数下限(多标签样本对每个标签各计一次)
SIM_BATCH = 20            # 单次模拟生成条数
MAX_BATCH_RETRIES = 5     # 单批失败重试上限,超限记缺口,不拼重复样本
CLEAN_CONCURRENCY = 4     # 网关单节点,并发固定 4(Task 6 验证过的安全值)
PRELABEL_CONCURRENCY = 4
SEED = 42
DOMAIN_MIN_SHARE = 0.80   # 模拟样本提到猫用品的比例下限(店铺是猫用品专营,不许域漂移)

# 猫用品域词表:这不是知识库 SKU 清单的复刻,而是一份**更宽的猫用品词汇**——
# 知识库六个 SKU(猫砂盆/饮水机/喂食器/猫爬架/加热垫/摄像头)+ 常见猫商品词
# (猫粮/冻干/猫零食/猫窝/猫抓板/猫碗/逗留棒/项圈等)+ 泛称「猫」「喵」。
# 域门槛判的是「有没有任何猫用品信号」,不是「是否命中知识库 SKU」:分类器在主题层面
# 与具体 SKU 无关,把词表收窄到六个 SKU 会让语料过拟合池子。命中任一即算提到猫用品。
# 「逗留棒」是「逗猫棒」的非标准写法,故意保留为错别字变体(与语料错别字风格一致)。
CAT_PRODUCT_TERMS: tuple[str, ...] = (
    "猫砂盆", "猫砂", "猫粮", "冻干", "猫零食", "猫条", "猫薄荷", "猫罐头",
    "饮水机", "喂食器", "猫爬架", "猫窝", "猫抓板", "猫碗", "逗留棒", "逗猫棒",
    "项圈", "加热垫", "摄像头", "猫包", "猫笼", "猫玩具", "猫", "喵",
)

# 知识库六个 SKU 的关键词,只用于在抽审头部标注「窄口径」比例,不参与门槛判定。
KB_SKU_TERMS: tuple[str, ...] = ("猫砂盆", "饮水机", "喂食器", "猫爬架", "加热垫", "摄像头")

# 风格比例的可复算口径:脚本汇总时直接打印,dev-notes 只抄这里的词表,避免口径漂移。
# 方言按「特征词命中」计,错别字按「域内常见错写」计,都是下界(真实比例只会更高)。
DIALECT_TERMS: tuple[str, ...] = (
    "俺", "咋整", "咋", "中不中", "嘞", "恁", "咱", "今儿", "忒", "呗", "咧", "哩", "啥子", "咯",
)
TYPO_TERMS: tuple[str, ...] = (
    "退活", "快弟", "台头", "优惠卷", "发漂", "密玛", "密马", "忘计", "补活", "卜到",
    "包油", "客复", "会元", "保休", "帐号", "介不", "补差介", "质亮", "评介", "维休",
)

# 单批模拟失败记录,供终端汇总与 dev-notes 如实记账
SIM_FAILURES: list[dict] = []


class _Cleaned(BaseModel):
    text: str = Field(description="只修正错别字与格式后的原句;不改语义、不改口语风格")


class _SimSample(BaseModel):
    text: str = Field(description="一条真实用户口吻的客服问题,不要回答")
    labels: list[str] = Field(description="该问题的主题类目名列表,只能取术语表原文")


class _SimBatch(BaseModel):
    samples: list[_SimSample] = Field(description="本批生成的问题样本")


CLEAN_PROMPT = """你是中文客服问句的清洗员。只做两件事:修正错别字、整理格式(多余空格、标点、全半角)。
不做:改语义、改方言或口语风格、扩写、缩写、回答问题、添加标签。
原句已经干净就原样返回;不要解释。
必须通过工具调用提交(text 字段),不要用纯文本回答。

用户原句:{text}"""

SIM_PROMPT_BODY = """你是猫用品电商「喵喵优选」的客服训练语料造数员。生成 {{n}} 条真实买家口吻的客服问题,并给每条打主题标签。

【店铺】喵喵优选是只卖猫用品的自营电商,不卖服装、鞋帽、食品(人吃的)、母婴、美妆、家电等任何非猫用品。
【在售商品】猫粮、冻干、猫零食、猫砂盆(智能猫砂盆 Pro/Lite/Max)、自动饮水机、自动喂食器、
猫爬架、猫窝、猫抓板、猫碗、逗留棒、项圈、加热垫、全景看护摄像头。
- 每条问题必须围绕上面这些猫用品(至少出现一个具体猫用品名或「猫」「喵」);
- 发票、运费、账号、支付、评价等通用售后问题也必须挂在猫用品订单上(如「猫砂盆能开发票吗」),
  不许出现裙子、衬衫、鞋、锅、婴儿用品、面膜、剃须刀、榨汁机等非本店商品。

【类目表】共 {n_classes} 类,labels 必须取类目名原文,一个字都不能改:
{terminology}

【本批目标类目】{name}
- 每条样本都必须覆盖「{name}」;{multi_clause}
- 其余样本只打「{name}」,不要因为类目相近就多打标签。

【风格配比】整批里:方言/口语约 15%(俺、咋整、中不中、嘞等,自然嵌入);
错别字约 10%(退活、快弟、台头、优惠卷等,一条最多一处);
{multi_style}其余为普通书面问法。

【写法】像真实买家在客服窗口里打的字,长短不一;类目表里的示例只说明边界,不要原样照抄;
不要重复同一句式或只换同义词;不要出现手机号、订单号、微信号;只出问题,不要回答。

【标签卫生】每条只打字面真正提到的诉求;「其他」只在确实对不上任何类目时单独使用,
不要和其他类目一起打。必须通过工具调用提交(samples 字段),不要用纯文本回答,也不要写解释。"""


def _sim_prompt(name: str) -> str:
    """按目标类目拼 SIM_PROMPT。

    「其他」批次不放「多诉求约 15%」条款:多诉求必然要带第二个类目,与「其他」不与其他
    类目混标的硬约束冲突;该类只造纯兜底问法。其余类目保留多诉求条款。
    """
    is_other = name == "其他"
    return SIM_PROMPT_BODY.format(
        n_classes=len(TOPIC_NAMES),
        terminology=terminology_table(),
        name=name,
        multi_clause="" if is_other else "允许约 15% 的多诉求样本顺带问另一个类目(此时 labels 打两个)",
        multi_style="" if is_other else "多诉求约 15%(一条问两件事);",
    )


def _log(message: str) -> None:
    print(message, flush=True)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    """原子写 jsonl:一行一条,`ensure_ascii=False`,LF 换行。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _write_text(path: Path, content: str) -> None:
    """原子写文本产物。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8", newline="\n")
    tmp.replace(path)


def _label_set(raw_labels: list[str]) -> list[str]:
    """只保留术语表内标签,按术语表顺序去重。"""
    hit = set(raw_labels) & set(TOPIC_NAMES)
    return [name for name in TOPIC_NAMES if name in hit]


def _count_labels(rows: list[dict]) -> Counter:
    """按标签出现次数计数:多标签样本对每个标签各计一次。"""
    return Counter(label for row in rows for label in row["labels"])


def _mentions_cat_product(text: str) -> bool:
    """文本是否提到本店猫用品(软校验,词表见 `CAT_PRODUCT_TERMS`)。"""
    return any(term in text for term in CAT_PRODUCT_TERMS)


def _domain_share(rows: list[dict]) -> float:
    """模拟样本中「提到猫用品」的比例;无模拟样本返回 0.0。"""
    sim_rows = [row for row in rows if row["origin"] == "simulated"]
    if not sim_rows:
        return 0.0
    hit = sum(1 for row in sim_rows if _mentions_cat_product(row["text"]))
    return hit / len(sim_rows)


def _term_share(rows: list[dict], terms: tuple[str, ...]) -> tuple[int, int]:
    """模拟样本里命中 `terms` 任一词的条数与总数,返回 `(hit, total)`。"""
    sim_rows = [row for row in rows if row["origin"] == "simulated"]
    hit = sum(1 for row in sim_rows if any(term in row["text"] for term in terms))
    return hit, len(sim_rows)


def _narrow_domain_shares(labeled: list[dict]) -> tuple[int, int]:
    """两个窄口径计数(只用于抽审头部的透明度说明,不参与门槛):
    - 只提非 KB SKU 猫用品(未命中六个知识库 SKU)的模拟样本数;
    - 既无 KB SKU 词、也无裸「猫」「喵」(只靠冻干/逗留棒/项圈等词上榜)的模拟样本数。
    """
    sim_rows = [row for row in labeled if row["origin"] == "simulated"]
    non_kb_only = sum(1 for row in sim_rows
                      if not any(term in row["text"] for term in KB_SKU_TERMS))
    no_kb_no_bare = sum(1 for row in sim_rows
                        if not any(term in row["text"] for term in KB_SKU_TERMS)
                        and "猫" not in row["text"] and "喵" not in row["text"])
    return non_kb_only, no_kb_no_bare


def _corpus_stamp(rows: list[dict]) -> str:
    """语料指纹:排序后全部文本的 SHA-256 前 12 位 + 行数,写进抽审文件防「旧抽审配新语料」。"""
    digest = hashlib.sha256("\n".join(sorted(row["text"] for row in rows)).encode("utf-8"))
    return f"{digest.hexdigest()[:12]}({len(rows)} 条)"


async def load_pool(limit: int = 1000) -> list[dict]:
    """只读捞池:返回 `[{"text","labels":[],"origin":"pool"}]`,空文本与精确重复当场去掉。"""
    settings = get_settings()
    engine = create_db_engine(settings)
    try:
        async with create_session_factory(engine)() as session:
            rows = await TopicClassificationsRepo(session).list_unclassified(limit=limit)
    finally:
        await engine.dispose()
    raw = [{"text": (row["text"] or "").strip(), "labels": [], "origin": "pool"}
           for row in rows]
    return dedupe(raw)


async def clean_texts(llm: BaseChatModel, texts: list[str],
                      concurrency: int = 4) -> list[str]:
    """LLM 只修错别字/格式,信号量限并发,返回顺序与输入一致;失败或空结果保留原文。"""
    semaphore = asyncio.Semaphore(concurrency)
    chain = ChatPromptTemplate.from_messages([("human", CLEAN_PROMPT)]) | llm.with_structured_output(
        _Cleaned, method="function_calling", tool_choice="required")

    async def _one(text: str) -> str:
        async with semaphore:
            try:
                raw = await chain.ainvoke({"text": text})
            except Exception as exc:  # noqa: BLE001 — 单条清洗失败保留原文,不中断流水线
                _log(f"[clean] 清洗失败,保留原文:{text!r} —— {type(exc).__name__}: {exc}")
                return text
            if raw is None:
                _log(f"[clean] 模型未返回结构化结果,保留原文:{text!r}")
                return text
            cleaned = (raw.text or "").strip()
            if not cleaned:
                _log(f"[clean] 模型返回空文本,保留原文:{text!r}")
                return text
            return cleaned

    return await asyncio.gather(*(_one(text) for text in texts))


def _validate_sim(samples: list[_SimSample], name: str) -> list[dict]:
    """模拟样本标签卫生——只校验,不硬塞标签。

    规则(与 SIM_PROMPT 的标签卫生条款一致):
    - 空文本丢弃;
    - 越界标签丢弃;去重后为空 → 唯一允许的填补:补上目标类目(模型没给有效标签);
    - 目标类目不是「其他」:模型给的标签里没有目标类目 → **丢弃整条**(说明这题其实不是
      目标类目的问题,硬塞标签只会造出错标样本);有目标类目则保留它 + 其余有效标签;
      模型多给的「其他」直接丢弃;
    - 目标类目是「其他」:模型没给有效标签 → 落「其他」;给了有效标签:
      只含「其他」→ 保留;含「其他」+ 真实类目 → 丢弃「其他」、保留真实类目(这是一条
      标注正确的多类目样本,不该扔);只含真实类目 → 按模型标签原样保留(它字面命中了
      真实诉求,不该被强行改成「其他」)。

    被丢弃的样本不计入 `got`,由 `simulate` 的补足循环继续要,直到凑够或重试耗尽。
    """
    out: list[dict] = []
    for sample in samples:
        text = (sample.text or "").strip()
        if not text:
            continue
        hit = _label_set(sample.labels)
        if not hit:                       # 模型没给任何有效标签:唯一允许补目标类目的情形
            out.append({"text": text, "labels": [name], "origin": "simulated"})
            continue
        if name == "其他":
            labels = [label for label in hit if label != "其他"] or ["其他"]
        else:
            if name not in hit:
                continue                  # 模型认为这题不属于目标类目:丢弃,不硬塞
            labels = [name] + [label for label in hit if label not in (name, "其他")]
        out.append({"text": text, "labels": labels, "origin": "simulated"})
    return out


async def simulate(llm: BaseChatModel, name: str, need: int) -> list[dict]:
    """为单个类目补 `need` 条模拟问题;小批多次,单批失败重试 ≤5 次,仍失败返回已得样本。"""
    chain = ChatPromptTemplate.from_messages([("human", _sim_prompt(name))]) | llm.with_structured_output(
        _SimBatch, method="function_calling", tool_choice="required")
    got: list[dict] = []
    seen: set[str] = set()
    batch_no = 0

    while len(got) < need:
        batch_no += 1
        request_n = min(SIM_BATCH, need - len(got))
        last_error = ""
        for attempt in range(1, MAX_BATCH_RETRIES + 1):
            try:
                raw = await chain.ainvoke({"name": name, "n": request_n})
            except Exception as exc:  # noqa: BLE001 — 单批失败重试,不中断整类
                last_error = f"{type(exc).__name__}: {exc}"
                _log(f"[simulate] {name} 批次 {batch_no} 第 {attempt}/{MAX_BATCH_RETRIES} 次失败:"
                     f"{last_error}")
                await asyncio.sleep(2 * attempt)
                continue
            if raw is None:
                last_error = "模型未返回结构化结果"
                _log(f"[simulate] {name} 批次 {batch_no} 第 {attempt}/{MAX_BATCH_RETRIES} 次失败:"
                     f"{last_error}")
                await asyncio.sleep(2 * attempt)
                continue
            valid = _validate_sim(raw.samples, name)
            fresh = [sample for sample in valid if sample["text"] not in seen]
            if not fresh:
                rejected = len(raw.samples) - len(valid)
                last_error = (f"批次无有效新样本(返回 {len(raw.samples)} 条,"
                              f"标签不合目标类目丢弃 {rejected} 条)")
                _log(f"[simulate] {name} 批次 {batch_no} 第 {attempt}/{MAX_BATCH_RETRIES} 次:"
                     f"{last_error}")
                await asyncio.sleep(2 * attempt)
                continue
            for sample in fresh:
                seen.add(sample["text"])
                got.append(sample)
            rejected = len(raw.samples) - len(valid)
            reject_note = f",标签校验丢弃 {rejected} 条" if rejected else ""
            _log(f"[simulate] {name} 批次 {batch_no}:请求 {request_n} 条,有效新增 {len(fresh)} 条"
                 f"{reject_note},累计 {min(len(got), need)}/{need}")
            break
        else:
            SIM_FAILURES.append({"class": name, "batch": batch_no,
                                 "attempts": MAX_BATCH_RETRIES, "error": last_error})
            _log(f"[simulate] {name} 批次 {batch_no} 连续 {MAX_BATCH_RETRIES} 次失败,停止该类补足")
            break

    return got[:need]


def load_overrides() -> dict[str, list[str]]:
    """读人工修正 `label_overrides.jsonl`;越界/空标签的行告警后忽略。"""
    if not OVERRIDES_PATH.exists():
        return {}
    overrides: dict[str, list[str]] = {}
    for index, line in enumerate(
            OVERRIDES_PATH.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            _log(f"[overrides] 第 {index} 行 JSON 解析失败,忽略:{exc}")
            continue
        if not isinstance(row, dict):
            # 合法 JSON 但不是对象(如 [..] / "str" / 42 / null):告警跳过,不中断
            _log(f"[overrides] 第 {index} 行不是 JSON 对象,忽略:{line!r}")
            continue
        text = str(row.get("text", "")).strip()
        raw_labels = row.get("labels")
        if not isinstance(raw_labels, list):
            # labels 可能是 42 / true / "发票" / 对象:不是列表就告警跳过,避免 _label_set TypeError
            _log(f"[overrides] 第 {index} 行 labels 不是列表,忽略:{line!r}")
            continue
        labels = _label_set(raw_labels)
        if not text or not labels:
            _log(f"[overrides] 第 {index} 行缺少 text 或标签全部越界,忽略:{line!r}")
            continue
        overrides[text] = labels
    _log(f"[overrides] 载入 {len(overrides)} 条人工修正")
    return overrides


def apply_overrides(rows: list[dict], overrides: dict[str, list[str]]) -> tuple[list[dict], set[str]]:
    """按 `text` 精确覆盖标签,返回 `(新 rows, 命中的 text 集合)`。"""
    if not overrides:
        return rows, set()
    matched: set[str] = set()
    out: list[dict] = []
    for row in rows:
        if row["text"] in overrides:
            matched.add(row["text"])
            row = {**row, "labels": list(overrides[row["text"]])}
        out.append(row)
    return out, matched


def _review_text(labeled: list[dict], overrides: dict[str, list[str]],
                 matched: set[str]) -> str:
    """拼 sample_review.md:真实池全量 + 每类模拟抽 5 条(seed=42)。"""
    pool_rows = [row for row in labeled if row["origin"] == "pool"]
    sim_rows = [row for row in labeled if row["origin"] == "simulated"]
    rng = random.Random(SEED)

    overrides_line = (f"人工修正:label_overrides.jsonl 命中 {len(matched)} 条"
                      if overrides else "人工修正:未发现 label_overrides.jsonl")
    sim_n = len(sim_rows)
    non_kb_only, no_kb_no_bare = _narrow_domain_shares(labeled)
    domain_line = (f"- 模拟样本提到本店猫用品的比例:{_domain_share(labeled):.1%}"
                   f"(下限 {DOMAIN_MIN_SHARE:.0%};口径=任何猫用品信号:知识库六个 SKU"
                   f" + 猫粮/冻干/猫窝/项圈等常见猫商品词 + 泛称「猫」「喵」)")
    narrow_line = (f"- 窄口径核对:仅命中非知识库 SKU 猫用品的 {non_kb_only}/{sim_n} 条"
                   f"({non_kb_only / sim_n:.1%});既无知识库 SKU 词也无裸「猫」「喵」的 "
                   f"{no_kb_no_bare}/{sim_n} 条({no_kb_no_bare / sim_n:.1%},靠冻干/逗留棒/项圈等上榜)"
                   if sim_n else "- 窄口径核对:无模拟样本")
    lines = [
        "# 语料抽审(待用户审阅)",
        "",
        f"- 生成时间:{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 语料指纹:{_corpus_stamp(labeled)}(排序后全部文本的 SHA-256 前 12 位;"
        f"与 corpus_labeled.jsonl 当前版本对不上即为过期抽审,须重跑)",
        f"- 语料总量:{len(labeled)}(真实池 {len(pool_rows)} 条 + 模拟 {len(sim_rows)} 条)",
        domain_line,
        narrow_line,
        f"- 模拟抽审:每类 5 条(seed={SEED});类内不足 5 条则全量列出",
        f"- {overrides_line}",
        "- 状态:**等待用户审阅**。本文件只导出待审样本;用户未审 ≠ 已通过。",
        "",
        f"## 真实池问题(全量 {len(pool_rows)} 条)",
        "",
    ]
    for index, row in enumerate(pool_rows, start=1):
        lines.append(f"{index}. {row['text']} → {'、'.join(row['labels'])}")

    lines += ["", "## 模拟样本抽审(每类 5 条)", ""]
    for name in TOPIC_NAMES:
        class_rows = [row for row in sim_rows if name in row["labels"]]
        picked = rng.sample(class_rows, min(5, len(class_rows))) if class_rows else []
        lines.append(f"### {name}(模拟 {len(class_rows)} 条,抽 {len(picked)} 条)")
        lines.append("")
        if not picked:
            lines.append("(无模拟样本)")
        for index, row in enumerate(picked, start=1):
            lines.append(f"{index}. {row['text']} → {'、'.join(row['labels'])}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _summarize(labeled: list[dict]) -> dict[str, int]:
    """打印并返回各类标签计数;风格比例按脚本内词表当场算,便于复现。"""
    counts = _count_labels(labeled)
    pool_n = sum(1 for row in labeled if row["origin"] == "pool")
    sim_n = sum(1 for row in labeled if row["origin"] == "simulated")
    _log("\n各类标签计数(按标签出现次数):")
    for name in TOPIC_NAMES:
        _log(f"  {name}:{counts.get(name, 0)}")
    _log(f"真实池 {pool_n} 条,模拟 {sim_n} 条,真实占比 {pool_n / len(labeled):.1%}")
    _log(f"语料总量 {len(labeled)}")
    if sim_n:
        multi = sum(1 for row in labeled if row["origin"] == "simulated" and len(row["labels"]) > 1)
        dialect_hit, _ = _term_share(labeled, DIALECT_TERMS)
        typo_hit, _ = _term_share(labeled, TYPO_TERMS)
        _log(f"模拟风格(词表见脚本常量,均为下界):多标签 {multi}/{sim_n} = {multi / sim_n:.1%};"
             f"方言 {dialect_hit}/{sim_n} = {dialect_hit / sim_n:.1%};"
             f"错别字 {typo_hit}/{sim_n} = {typo_hit / sim_n:.1%}")
        _log(f"  方言词表:{'/'.join(DIALECT_TERMS)}")
        _log(f"  错别字词表:{'/'.join(TYPO_TERMS)}")
    return {name: counts.get(name, 0) for name in TOPIC_NAMES}


async def build() -> int:
    started = time.monotonic()
    settings = get_settings()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 捞取
    raw = await load_pool(limit=1000)
    _log(f"[1/5] 池内待归类 {len(raw)} 条(精确去重后)")
    if not raw:
        _log("池内没有可用的未归类问题,无法构建语料")
        return 1
    _write_jsonl(RAW_PATH, raw)
    _log(f"  → {RAW_PATH}")

    # 2. 清洗:脱敏 → 去重 → LLM 修错别字/格式 → 再去重
    desensitized = dedupe([{"text": desensitize(row["text"]), "labels": [], "origin": "pool"}
                           for row in raw])
    clean_llm = get_chat_model(settings, temperature=0)
    cleaned = await clean_texts(clean_llm, [row["text"] for row in desensitized],
                                concurrency=CLEAN_CONCURRENCY)
    clean_rows = dedupe([{"text": text, "labels": [], "origin": "pool"} for text in cleaned])
    _log(f"[2/5] 清洗完成:{len(raw)} → {len(clean_rows)} 条(脱敏+清洗后再去重)")
    _write_jsonl(CLEAN_PATH, clean_rows)
    _log(f"  → {CLEAN_PATH}")

    # 3. 预标
    labels = await prelabel_batch(clean_llm, [row["text"] for row in clean_rows],
                                  concurrency=PRELABEL_CONCURRENCY)
    pool_rows = [{"text": row["text"], "labels": _label_set(raw_labels) or ["其他"],
                  "origin": "pool"}
                 for row, raw_labels in zip(clean_rows, labels, strict=True)]
    overrides = load_overrides()
    pool_rows, matched = apply_overrides(pool_rows, overrides)
    mixed_other = [row for row in pool_rows if "其他" in row["labels"] and len(row["labels"]) > 1]
    if mixed_other:
        _log(f"[预标] 「其他」与其他类目混标 {len(mixed_other)} 条(保留原预标,供抽审关注):"
             f"{[row['text'] for row in mixed_other[:3]]}")
    _log(f"[3/5] 预标完成:{len(pool_rows)} 条(标签出现 {sum(len(r['labels']) for r in pool_rows)} 次)")

    # 4. 模拟补足
    sim_llm = get_chat_model(settings, temperature=0.8)
    labeled = list(pool_rows)
    existing = {row["text"] for row in labeled}
    _log("[4/5] 模拟补足:")
    for name in TOPIC_NAMES:
        for _ in range(2):
            need = TARGET_PER_CLASS - _count_labels(labeled).get(name, 0)
            if need <= 0:
                break
            failures_before = len(SIM_FAILURES)
            _log(f"  {name}:还差 {need} 条")
            got = await simulate(sim_llm, name, need)
            fresh = [sample for sample in got if sample["text"] not in existing]
            for sample in fresh:
                existing.add(sample["text"])
            labeled.extend(fresh)
            # 只有「生成的样本被跨批精确去重吃掉」才再补一轮;批次失败已达 5 次上限的不再重试
            if len(fresh) == len(got) or len(SIM_FAILURES) > failures_before:
                break
        shortfall = TARGET_PER_CLASS - _count_labels(labeled).get(name, 0)
        if shortfall > 0:
            _log(f"  {name}:仍缺 {shortfall} 条(不拼重复样本,如实记缺口)")
        else:
            _log(f"  {name}:达标({_count_labels(labeled)[name]} 次)")

    # 5. 覆盖最终生效(模拟样本文本可能被用户写进 overrides)
    labeled, matched_final = apply_overrides(labeled, overrides)
    matched |= matched_final
    labeled = dedupe(labeled)

    unknown_labels = sorted({label for row in labeled for label in row["labels"]
                             if label not in TOPIC_NAMES})
    empty_texts = [row for row in labeled if not row["text"].strip()]
    if unknown_labels or empty_texts:
        _log(f"内部错误:越界标签 {unknown_labels},空文本 {len(empty_texts)} 条")
        return 1
    _write_jsonl(LABELED_PATH, labeled)
    _log(f"  → {LABELED_PATH}")

    unmatched = sorted(set(overrides) - matched)
    if unmatched:
        _log(f"[overrides] {len(unmatched)} 条未匹配任何语料文本(检查是否照抄了未清洗的原句):"
             f"{unmatched[:3]}")

    # 6. 抽审导出
    counts = _summarize(labeled)
    _write_text(REVIEW_PATH, _review_text(labeled, overrides, matched))
    _log(f"[5/5] 抽审文件 → {REVIEW_PATH}")

    short = {name: count for name, count in counts.items() if count < TARGET_PER_CLASS}
    domain = _domain_share(labeled)
    _log(f"\n模拟样本提到本店猫用品的比例:{domain:.1%}(下限 {DOMAIN_MIN_SHARE:.0%};"
         f"口径=任何猫用品信号,非仅知识库六 SKU)")
    non_kb_only, no_kb_no_bare = _narrow_domain_shares(labeled)
    sim_total = sum(1 for row in labeled if row["origin"] == "simulated")
    if sim_total:
        _log(f"窄口径核对:仅非知识库 SKU 猫用品 {non_kb_only}/{sim_total} = {non_kb_only / sim_total:.1%};"
             f"无 KB SKU 且无裸「猫」「喵」 {no_kb_no_bare}/{sim_total} = {no_kb_no_bare / sim_total:.1%}")
    if SIM_FAILURES:
        _log(f"模拟批次失败 {len(SIM_FAILURES)} 次(均已重试 ≤{MAX_BATCH_RETRIES} 次):")
        for item in SIM_FAILURES:
            _log(f"  - {item['class']} 批次 {item['batch']}:{item['error']}")
    elapsed = time.monotonic() - started
    _log(f"\n完成:语料总量 {len(labeled)},耗时 {elapsed / 60:.1f} 分钟")
    if short:
        _log(f"未达标类目(低于 {TARGET_PER_CLASS}):{short}")
        return 1
    if domain < DOMAIN_MIN_SHARE:
        _log(f"域漂移:模拟样本提到猫用品的比例 {domain:.1%} < {DOMAIN_MIN_SHARE:.0%},"
             f"检查 SIM_PROMPT 的店铺/商品口径")
        return 1
    _log(f"全部 {len(TOPIC_NAMES)} 类标签计数 ≥ {TARGET_PER_CLASS}")
    return 0


def main() -> None:
    sys.exit(asyncio.run(build()))


if __name__ == "__main__":
    main()
