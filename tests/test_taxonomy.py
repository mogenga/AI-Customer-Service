# tests/test_taxonomy.py
"""17 类权威表单源契约:顺序即 label id、边界说明非空、近邻口径与原样术语表。"""
from app.core.taxonomy import (ID2LABEL, LABEL2ID, NUM_CLASSES, TOPIC_CLASSES,
                               TOPIC_NAMES, terminology_table)

EXPECTED = ("退换货", "物流", "尺码", "发票", "质量问题", "运费", "优惠活动", "价保",
            "支付", "订单修改", "库存补货", "商品信息", "保修维修", "账号",
            "会员积分", "评价", "其他")

def test_seventeen_classes_in_canonical_order():
    assert TOPIC_NAMES == EXPECTED
    assert NUM_CLASSES == 17

def test_ids_roundtrip():
    assert {LABEL2ID[n] for n in TOPIC_NAMES} == set(range(17))
    assert all(ID2LABEL[LABEL2ID[n]] == n for n in TOPIC_NAMES)

def test_every_class_has_boundary_and_examples():
    for c in TOPIC_CLASSES:
        assert c.boundary.strip()
        assert len(c.examples) >= 2

def test_near_neighbour_boundaries_are_explicit():
    t = terminology_table()
    assert "修归保修维修" in t and "退归退换货" in t
    assert "运费管钱" in t and "物流管货" in t
    assert "价保是补差价" in t and "优惠活动是券和满减" in t

def test_terminology_table_lists_all_names():
    t = terminology_table()
    assert t.count("\n") + 1 == 17
    for name in TOPIC_NAMES:
        assert f"- {name}:" in t
