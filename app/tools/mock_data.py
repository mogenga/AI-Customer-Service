# app/tools/mock_data.py
"""mock 工具的假数据生成器:随机但结构固定。真实场景这些数据来自电商/物流系统 API。"""
import random
from datetime import datetime, timedelta

ORDER_STATUSES = ["待发货", "运输中", "已签收", "售后中"]
CARRIERS = ["顺丰速运", "中通快递", "京东物流", "圆通速递"]
EVENT_STAGES = ["已下单", "已发货", "运输中", "派送中", "已签收"]
PRODUCT_TITLES = ["无线蓝牙耳机", "机械键盘", "便携咖啡机", "儿童保温杯", "零重力躺椅"]
PRODUCT_TAGS = ["官方自营", "次日达", "24h发货", "赠运费险", "好评率98%"]

_TITLES = ["真无线降噪耳机", "104键机械键盘", "意式半自动咖啡机", "316不锈钢保温杯"]


def random_order(order_id: str) -> dict:
    item = {"title": random.choice(_TITLES), "qty": random.randint(1, 3),
            "price": f"¥{random.uniform(39, 999):.2f}"}
    return {
        "order_id": order_id,
        "status": random.choice(ORDER_STATUSES),
        "amount": f"¥{random.uniform(59, 1999):.2f}",
        "items": [item],
        "created_at": (datetime.now() - timedelta(days=random.randint(0, 6))).strftime("%Y-%m-%d %H:%M"),
    }


def random_product(product_id: str) -> dict:
    return {
        "product_id": product_id,
        "title": random.choice(PRODUCT_TITLES),
        "price": f"¥{random.uniform(29, 899):.2f}",
        "stock": random.randint(0, 500),
        "tags": random.sample(PRODUCT_TAGS, k=2),
    }


def random_logistics(order_id: str) -> dict:
    stage = random.randint(2, len(EVENT_STAGES))
    reached = EVENT_STAGES[:stage]
    base = datetime.now()
    events = []
    offset = 0.0
    for s in reversed(reached):
        events.append({"time": (base - timedelta(hours=offset)).strftime("%Y-%m-%d %H:%M"),
                       "status": s, "desc": f"包裹已{s}"})
        offset += random.randint(3, 12)
    return {
        "order_id": order_id,
        "carrier": random.choice(CARRIERS),
        "tracking_no": str(random.randint(10**11, 10**12 - 1)),
        "events": events,
    }
