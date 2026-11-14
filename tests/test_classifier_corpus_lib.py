# tests/test_classifier_corpus_lib.py
"""语料纯函数:脱敏/去重/分层划分/泄漏硬闸(无网络、无 DB、无 LLM)。"""
from app.core.taxonomy import TOPIC_NAMES
from scripts.classifier.corpus_lib import assert_no_leak, dedupe, desensitize, split_dataset

def test_desensitize_masks_phone_and_order_and_wx():
    assert desensitize("我手机13812345678,订单号2026111200012345") == \
        "我手机[手机号],订单号[单号]"
    assert desensitize("加我微信:abc_12345") == "加我微信[账号]"
    assert desensitize("MH-LP100 怎么清洗") == "MH-LP100 怎么清洗"

def test_desensitize_masks_standalone_phone_as_phone():
    # 计划原文断言「11 位手机号落 [单号]」不成立:手机规则先跑,任何独立 11 位手机号
    # 都按 [手机号] 脱敏(更安全的隐私默认)。计划缺陷已按控制器裁定修正。
    assert desensitize("订单 13812345678 到了吗") == "订单 [手机号] 到了吗"

def test_dedupe_keeps_first_and_strips():
    out = dedupe([{"text": " a "}, {"text": "a"}, {"text": "b"}, {"text": ""}])
    assert [s["text"] for s in out] == ["a", "b"]

def _samples(n_per_class: int = 20) -> list[dict]:
    out = []
    for name in TOPIC_NAMES:
        for i in range(n_per_class):
            out.append({"text": f"{name}-{i}", "labels": [name]})
    return out

def test_split_ratio_and_no_leak():
    train, val, test = split_dataset(_samples())
    total = len(train) + len(val) + len(test)
    assert total == 17 * 20
    assert abs(len(test) / total - 0.1) < 0.02
    assert abs(len(val) / total - 0.1) < 0.02
    assert_no_leak(train, val, test)

def test_every_class_appears_in_each_split():
    train, val, test = split_dataset(_samples())
    for split in (train, val, test):
        seen = {lb for s in split for lb in s["labels"]}
        assert seen == set(TOPIC_NAMES)

def test_tiny_combo_goes_to_train_only():
    small = [{"text": f"tiny-{i}", "labels": ["账号", "评价"]} for i in range(2)]
    train, val, test = split_dataset(small)
    assert len(train) == 2 and val == [] and test == []

def test_assert_no_leak_raises_on_overlap():
    import pytest
    with pytest.raises(ValueError):
        assert_no_leak([{"text": "x"}], [{"text": "x"}], [])
