# scripts/classifier/build_dataset.py
"""数据集划分与训练集增强:970 条语料 → 80/10/10 三份 + 仅训练集扩 1 个变体。

用法: NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python scripts/classifier/build_dataset.py
前置: data/classifier/corpus_labeled.jsonl 已由 build_corpus.py 产出;本地模型网关可用。
退出码: 0 = 三份数据集落盘、无泄漏、17 类在 val/test 各至少 1 条、增强失败率 ≤20%;
        1 = 增强失败率 >20%(网关不可用/大面积失败,此时不落盘,避免残缺数据被下游误用)
            或泄漏/类目缺失(不静默通过)。

流程与口径(spec D6):
1. 读 corpus_labeled.jsonl,按 label_overrides.jsonl 的 text 精确覆盖标签(未命中告警);
2. split_dataset(seed=42) 80/10/10 分层划分;
3. 类目在场修复:split 的 round(n*0.1) 可能让小组合里的类目在 val/test 缺席——
   缺哪类就按确定性规则(标签数最少、文本字典序)从 train 搬一条含该类目的样本过去,
   每一步打印;搬完仍缺即报错退出,不静默放过;
4. 增强只扩训练集:每条训练样本 LLM 改写 1 个变体(同义词替换/句式微调),标签继承,
   origin="augmented";变体撞任何原句(含 val/test)或撞已收变体即丢弃,单条失败记录后跳过;
5. 补数只进训练集:读 supplement_sizefit.jsonl(Task 13 验收 3 的短句多诉求手写样本),
   **在划分之后**并入 train,origin="supplement";文本与 train/val/test/增强原句任一相同即丢弃
   (val/test 不动);补数同样过 assert_no_leak;
6. assert_no_leak 硬闸;打印三份条数 + 每类计数;原子写 {"text","labels"}。
   三份产物属运行期数据(.gitignore),重跑即全量重建。
"""
import asyncio
import json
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
from app.core.taxonomy import TOPIC_NAMES  # noqa: E402
from scripts.classifier.build_corpus import apply_overrides, load_overrides  # noqa: E402
from scripts.classifier.corpus_lib import assert_no_leak, dedupe, split_dataset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data/classifier"
LABELED_PATH = DATA_DIR / "corpus_labeled.jsonl"
SUPPLEMENT_PATH = DATA_DIR / "supplement_sizefit.jsonl"
DATASET_DIR = DATA_DIR / "dataset"

AUGMENT_CONCURRENCY = 4   # 网关单节点,沿用流水线的并发 4
AUGMENT_TEMPERATURE = 0.7  # 改写要有多样性,又别太放飞;失败即丢弃,不需要重试退避
MAX_FAILURE_RATE = 0.20   # 增强失败率超过两成即视为网关/流水线故障,退出码 1
SEED = 42

AUGMENT_PROMPT = f"""你是中文客服问句的改写员。把买家原话换一种说法,主题诉求一个不能多、一个不能少。

【改写方式】同义词替换、句式微调(换语序、口语/书面口吻互换、增删语气词);商品与场景保持不变。
【硬约束】
- 原句的主题标注是「{{labels}}」;改写后按字面判断仍必须正好命中这些主题,不新增诉求,不丢诉求;
- 不回答、不解释、不扩写、不合并诉求;长度与原句相当;
- 保留原句的方言/错别字风格(有就保留,没有不要刻意加);不要出现手机号、订单号、微信号。

结果必须通过工具调用提交(text 字段),不要用纯文本回答,也不要写解释。

原句:{{text}}"""


class _Variant(BaseModel):
    text: str = Field(description="改写后的客服问句,语义、主题诉求与原句完全一致")


def _log(message: str) -> None:
    print(message, flush=True)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    """原子写数据集 jsonl:只落 `{"text","labels"}`,`ensure_ascii=False`,LF 换行。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps({"text": row["text"], "labels": row["labels"]},
                                    ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_labeled() -> list[dict]:
    """读 corpus_labeled.jsonl;文本/标签不合法的行直接报错(不把脏数据带进划分)。"""
    rows: list[dict] = []
    for index, line in enumerate(LABELED_PATH.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        text = str(row.get("text", "")).strip()
        labels = row.get("labels")
        if not text or not isinstance(labels, list) or not labels:
            raise SystemExit(f"{LABELED_PATH} 第 {index} 行缺少 text/labels:{line!r}")
        unknown = [label for label in labels if label not in TOPIC_NAMES]
        if unknown:
            raise SystemExit(f"{LABELED_PATH} 第 {index} 行有术语表外标签 {unknown}:{line!r}")
        rows.append({"text": text, "labels": labels, "origin": row.get("origin", "")})
    return rows


def load_supplement(path: Path = SUPPLEMENT_PATH) -> list[dict]:
    """读补数文件;文件不存在即视为无补数(不算错),行内校验同 load_labeled。"""
    if not path.is_file():
        _log(f"[supplement] 无补数文件 {path},跳过")
        return []
    rows: list[dict] = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        text = str(row.get("text", "")).strip()
        labels = row.get("labels")
        if not text or not isinstance(labels, list) or not labels:
            raise SystemExit(f"{path} 第 {index} 行缺少 text/labels:{line!r}")
        unknown = [label for label in labels if label not in TOPIC_NAMES]
        if unknown:
            raise SystemExit(f"{path} 第 {index} 行有术语表外标签 {unknown}:{line!r}")
        rows.append({"text": text, "labels": labels, "origin": "supplement"})
    return rows


def merge_supplement(train: list[dict], supplement: list[dict],
                     forbidden: set[str]) -> tuple[list[dict], int]:
    """补数并入 train:文本已出现在 train/val/test 或增强原句里的一律丢弃,保序去重。"""
    seen = {row["text"] for row in train} | forbidden
    accepted: list[dict] = []
    dropped: list[str] = []
    for row in supplement:
        if row["text"] in seen:
            dropped.append(row["text"])
            continue
        seen.add(row["text"])
        accepted.append(row)
    if dropped:
        _log(f"[supplement] 与已有文本重复,丢弃 {len(dropped)} 条:{dropped[:3]}")
    _log(f"[supplement] 收入 {len(accepted)}/{len(supplement)} 条")
    return accepted, len(dropped)


def _present(rows: list[dict]) -> set[str]:
    return {label for row in rows for label in row["labels"]}


def ensure_class_presence(train: list[dict], val: list[dict], test: list[dict]) -> list[dict]:
    """保证 17 类在 val 与 test 各至少出现 1 次;缺哪类就从 train 搬一条,打印每一步。

    候选选取确定性:含该类目的 train 样本里,标签数最少者优先(对其它类目干扰最小),
    并列取文本字典序最小者。搬走的样本从 train 移除,同一条不会被搬第二次。
    """
    moves: list[dict] = []
    for split_name, deficient in (("val", val), ("test", test)):
        for name in TOPIC_NAMES:
            if name in _present(deficient):
                continue
            candidates = [row for row in train if name in row["labels"]]
            if not candidates:
                raise RuntimeError(f"train 里没有任何含「{name}」的样本,无法修复 {split_name} 的类目在场")
            pick = min(candidates, key=lambda row: (len(row["labels"]), row["text"]))
            train.remove(pick)
            deficient.append(pick)
            moves.append({"class": name, "split": split_name, "text": pick["text"],
                          "labels": list(pick["labels"])})
            _log(f"[presence] {split_name} 缺「{name}」→ 从 train 搬 1 条:{pick['text']!r}"
                 f"(标签 {'、'.join(pick['labels'])})")
    for split_name, split in (("val", val), ("test", test)):
        missing = [name for name in TOPIC_NAMES if name not in _present(split)]
        if missing:
            raise RuntimeError(f"类目在场修复后 {split_name} 仍缺:{missing}")
    if not moves:
        _log("[presence] 17 类已在 val/test 各至少出现 1 次,无需搬移")
    return moves


async def augment_one(llm: BaseChatModel, sample: dict) -> str | None:
    """单条改写:结构化输出 `_Variant`;调用异常/空结果返回 None(由调用方跳过)。"""
    chain = ChatPromptTemplate.from_messages([("human", AUGMENT_PROMPT)]) | llm.with_structured_output(
        _Variant, method="function_calling", tool_choice="required")
    try:
        raw = await chain.ainvoke({"text": sample["text"], "labels": "、".join(sample["labels"])})
    except Exception as exc:  # noqa: BLE001 — 单条增强失败不能中断整批
        _log(f"[augment] 改写失败,丢弃:{sample['text']!r} —— {type(exc).__name__}: {exc}")
        return None
    if raw is None:      # 模型没走工具通道(强制 tool_choice 后理论上不再发生),同样要出声
        _log(f"[augment] 模型未返回结构化结果,丢弃:{sample['text']!r}")
        return None
    text = (raw.text or "").strip()
    if not text:
        _log(f"[augment] 模型返回空文本,丢弃:{sample['text']!r}")
        return None
    return text


async def augment_train(llm: BaseChatModel, samples: list[dict], forbidden: set[str],
                        concurrency: int = AUGMENT_CONCURRENCY) -> tuple[list[dict], Counter]:
    """为每条训练样本生成 1 个变体;标签继承,撞任何原句/已收变体即丢弃。

    返回 `(accepted, stats)`,stats 统计 failed/identical/duplicate。变体按训练样本原顺序
    处理,同一变体文本只收第一次出现,保证结果确定。
    """
    semaphore = asyncio.Semaphore(concurrency)
    done = 0

    async def _one(sample: dict) -> tuple[dict, str | None]:
        nonlocal done
        async with semaphore:
            variant = await augment_one(llm, sample)
        done += 1
        if done % 50 == 0 or done == len(samples):
            _log(f"[augment] 进度 {done}/{len(samples)}")
        return sample, variant

    results = await asyncio.gather(*(_one(sample) for sample in samples))
    accepted: list[dict] = []
    seen = set(forbidden)
    stats: Counter = Counter()
    for sample, variant in results:
        if variant is None:
            stats["failed"] += 1
            continue
        if variant == sample["text"]:
            stats["identical"] += 1
            continue
        if variant in seen:              # 撞原句(含 val/test)或撞已收变体
            stats["duplicate"] += 1
            continue
        seen.add(variant)
        accepted.append({"text": variant, "labels": list(sample["labels"]),
                         "origin": "augmented"})
    return accepted, stats


def _count_labels(rows: list[dict]) -> Counter:
    return Counter(label for row in rows for label in row["labels"])


def _print_split(name: str, rows: list[dict], total: int) -> None:
    """打印单份的条数、占比与每类计数。"""
    counts = _count_labels(rows)
    _log(f"\n{name}:{len(rows)} 条(占 {len(rows) / total:.1%})")
    line = "  " + "  ".join(f"{label}:{counts.get(label, 0)}" for label in TOPIC_NAMES)
    _log(line)


async def build() -> int:
    started = time.monotonic()
    settings = get_settings()

    rows = load_labeled()
    _log(f"[1] 读入语料 {len(rows)} 条")
    overrides = load_overrides()
    rows, matched = apply_overrides(rows, overrides)
    unmatched = sorted(set(overrides) - matched)
    if unmatched:
        _log(f"[overrides] {len(unmatched)} 条未匹配任何语料文本(检查是否照抄了未清洗的原句):"
             f"{unmatched[:3]}")
    deduped = dedupe(rows)
    if len(deduped) != len(rows):
        _log(f"[2] 精确去重:{len(rows)} → {len(deduped)} 条")
    rows = deduped

    train, val, test = split_dataset(rows, seed=SEED)
    _log(f"[3] 划分(seed={SEED}):train {len(train)} / val {len(val)} / test {len(test)}")
    moves = ensure_class_presence(train, val, test)
    _log(f"[3b] 类目在场修复搬移 {len(moves)} 条")

    llm = get_chat_model(settings, temperature=AUGMENT_TEMPERATURE)
    forbidden = {row["text"] for row in rows}
    _log(f"[4] 训练集增强:{len(train)} 条,并发 {AUGMENT_CONCURRENCY}")
    augmented, stats = await augment_train(llm, train, forbidden)
    _log(f"[4] 增强完成:收入 {len(augmented)} 条;失败 {stats['failed']}、"
         f"与原句相同 {stats['identical']}、撞已有文本 {stats['duplicate']}")

    supplement = load_supplement()
    accepted_supplement, _ = merge_supplement(train + augmented, supplement, forbidden)
    train_all = train + augmented + accepted_supplement
    assert_no_leak(train_all, val, test)     # 硬闸:泄漏即 ValueError

    # 失败率闸在落盘前:>20% 说明网关/流水线有系统性问题,残缺数据集不落盘,
    # 避免下游按「文件存在」误以为数据可用。
    attempts = len(train)
    failure_rate = stats["failed"] / attempts if attempts else 0.0
    if failure_rate > MAX_FAILURE_RATE:
        _log(f"[5] 增强失败率 {failure_rate:.1%} > {MAX_FAILURE_RATE:.0%}:网关可能不可用,"
             f"数据集不完整,不落盘,须排查后重跑")
        return 1
    _log(f"[5] assert_no_leak 通过:三份文本两两交集为 0;增强失败率 {failure_rate:.1%}")

    _write_jsonl(DATASET_DIR / "train.jsonl", train_all)
    _write_jsonl(DATASET_DIR / "val.jsonl", val)
    _write_jsonl(DATASET_DIR / "test.jsonl", test)
    total = len(train_all) + len(val) + len(test)
    _print_split("train", train_all, total)
    _log(f"  其中原始 {len(train)} 条 + 增强 {len(augmented)} 条 + 补数 {len(accepted_supplement)} 条")
    _print_split("val", val, total)
    _print_split("test", test, total)
    _log(f"\n产物目录:{DATASET_DIR}")
    elapsed = time.monotonic() - started
    _log(f"完成:耗时 {elapsed / 60:.1f} 分钟")
    return 0


def main() -> None:
    sys.exit(asyncio.run(build()))


if __name__ == "__main__":
    main()
