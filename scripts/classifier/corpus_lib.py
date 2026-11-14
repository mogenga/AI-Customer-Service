# scripts/classifier/corpus_lib.py
"""语料纯函数:脱敏 / 去重 / 80-10-10 分层划分 / 泄漏硬闸。

脱敏按固定顺序替换,保证互不吃掉:
1. 手机号 `(?<!\\d)1[3-9]\\d{9}(?!\\d)` → `[手机号]`(独立的 11 位手机号 token);
2. ≥10 位连续数字 `\\d{10,}` → `[单号]`(订单号等更长数字串;已脱敏的手机号不再含数字);
3. 微信/QQ 号 → 保留前缀 + `[账号]`(字母数字账号;纯数字长账号会先被第 2 条落 `[单号]`,
   同样不泄露)。
字母开头的商品型号(如 `MH-LP100`)不含长数字串,原样保留。
注意:计划原文断言「订单 13812345678 到了吗」里的手机号落 `[单号]` 不成立——手机规则先跑,
任何独立 11 位手机号都按 `[手机号]` 脱敏(更安全的隐私默认),该断言已按裁定修正。

划分按 spec D6:按标签组合分层,组合 <10 条并进其 label id 最小标签的单标签层;
层内 <3 条全给训练集,否则按 80/10/10 切(train/val/test),seed 固定可复现。
三份互斥由 `assert_no_leak` 硬闸校验(泄漏即 ValueError)。
"""
import random
import re

from app.core.taxonomy import LABEL2ID

_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_LONG_NUMBER_RE = re.compile(r"\d{10,}")
_WECHAT_RE = re.compile(r"(微信|weixin|wx|QQ|qq)[号:： ]*[A-Za-z0-9_-]{5,}")


def desensitize(text: str) -> str:
    """手机号 → `[手机号]`,≥10 位连续数字 → `[单号]`,微信/QQ 号 → 前缀 + `[账号]`。"""
    text = _PHONE_RE.sub("[手机号]", text)
    text = _LONG_NUMBER_RE.sub("[单号]", text)
    return _WECHAT_RE.sub(r"\1[账号]", text)


def dedupe(samples: list[dict]) -> list[dict]:
    """按 `text.strip()` 去重保序:保留首次出现,空文本丢弃,返回样本的浅拷贝。"""
    seen: set[str] = set()
    out: list[dict] = []
    for sample in samples:
        text = sample["text"].strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append({**sample, "text": text})
    return out


def _combo_key(sample: dict) -> tuple[str, ...]:
    """标签组合键:去重后按 label id 升序,保证同一组合的不同书写顺序落同层。"""
    return tuple(sorted(set(sample["labels"]), key=LABEL2ID.__getitem__))


def split_dataset(samples: list[dict], seed: int = 42) -> tuple[list, list, list]:
    """80/10/10 分层划分,返回 `(train, val, test)`;层内 <3 条全给训练集。"""
    combos: dict[tuple[str, ...], list[dict]] = {}
    for sample in samples:
        combos.setdefault(_combo_key(sample), []).append(sample)

    strata: dict[tuple[str, ...], list[dict]] = {}
    for key, rows in combos.items():
        # 组合 <10 条:并进其 label id 最小标签的单标签层(单标签组合即并入自身)
        target = key if len(rows) >= 10 else (key[0],)
        strata.setdefault(target, []).extend(rows)

    rng = random.Random(seed)
    train: list[dict] = []
    val: list[dict] = []
    test: list[dict] = []
    for key in sorted(strata, key=lambda k: tuple(LABEL2ID[n] for n in k)):
        rows = strata[key]
        if len(rows) < 3:
            train.extend(rows)
            continue
        rng.shuffle(rows)
        n_val = max(1, round(len(rows) * 0.1))
        n_test = max(1, round(len(rows) * 0.1))
        test.extend(rows[:n_test])
        val.extend(rows[n_test:n_test + n_val])
        train.extend(rows[n_test + n_val:])
    return train, val, test


def assert_no_leak(train: list[dict], val: list[dict], test: list[dict]) -> None:
    """三份文本两两交集非空即 `raise ValueError`(泄漏硬闸)。"""
    splits = {"train": train, "val": val, "test": test}
    texts = {name: {s["text"] for s in split} for name, split in splits.items()}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = texts[left] & texts[right]
        if overlap:
            examples = sorted(overlap)[:3]
            raise ValueError(
                f"数据集泄漏:{left}/{right} 交集 {len(overlap)} 条,例如 {examples}"
            )
