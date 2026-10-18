# app/tools/mock_data.py
"""mock 工具的假数据生成器:订单/物流为固定演示数据,商品随机。真实场景这些数据来自电商/物流系统 API。"""
import random

ORDER_STATUSES = ["待发货", "运输中", "已签收", "售后中"]
CARRIERS = ["顺丰速运", "中通快递", "京东物流", "圆通速递"]
EVENT_STAGES = ["已下单", "已发货", "运输中", "派送中", "已签收"]
PRODUCT_TITLES = ["无线蓝牙耳机", "机械键盘", "便携咖啡机", "儿童保温杯", "零重力躺椅"]
PRODUCT_TAGS = ["官方自营", "次日达", "24h发货", "赠运费险", "好评率98%"]

# 固定订单源:售后子流程(订单卡片/7 天判断)依赖确定性数据,不要改成随机。
# 外层形状与旧 random_order() 一致;1001 已签收便于 Agent 判断 7 天无理由。
FIXED_ORDERS: dict[str, dict] = {
    "1001": {
        "order_id": "1001",
        "status": "已签收",
        "amount": "¥599.00",
        "items": [{"title": "真无线降噪耳机", "qty": 1, "price": "¥599.00"}],
        "created_at": "2026-10-08 10:24",
        "signed_at": "2026-10-15 14:30",
    },
    "1002": {
        "order_id": "1002",
        "status": "运输中",
        "amount": "¥658.00",
        "items": [{"title": "104键机械键盘", "qty": 2, "price": "¥329.00"}],
        "created_at": "2026-10-14 19:05",
        "signed_at": None,
    },
    "1003": {
        "order_id": "1003",
        "status": "待发货",
        "amount": "¥89.90",
        "items": [{"title": "316不锈钢保温杯", "qty": 1, "price": "¥89.90"}],
        "created_at": "2026-10-16 09:12",
        "signed_at": None,
    },
}

# 阶段 → 轨迹描述(避免「包裹已已签收」这类拼接,Agent 会原样引用给用户)
_STAGE_DESCS = {
    "已下单": "订单已提交,等待商家发货",
    "已发货": "包裹已发货",
    "运输中": "包裹运输中",
    "派送中": "包裹派送中",
    "已签收": "包裹已签收,感谢使用",
}

# 每个固定订单的物流:承运商 / 运单号 / 轨迹时间(升序,阶段数由时间条数决定)
_LOGISTICS: dict[str, dict] = {
    "1001": {
        "carrier": "顺丰速运",
        "tracking_no": "SF1234567890123",
        "times": ["2026-10-08 11:02", "2026-10-09 08:30", "2026-10-14 09:40",
                  "2026-10-15 09:05", "2026-10-15 14:30"],
    },
    "1002": {
        "carrier": "中通快递",
        "tracking_no": "ZT78945612301234",
        "times": ["2026-10-15 10:30", "2026-10-15 21:08", "2026-10-16 08:45"],
    },
    "1003": {
        "carrier": "京东物流",
        "tracking_no": "JD9001234567890",
        "times": ["2026-10-16 09:12"],
    },
}

_NOT_FOUND = "order_not_found"


def _unknown_order(order_id: str) -> dict:
    return {"error": _NOT_FOUND, "order_id": order_id}


def list_orders() -> list[dict]:
    """订单卡片候选:order_id/title/status/amount/signed_at(顺序稳定 1001→1003)。"""
    return [
        {
            "order_id": o["order_id"],
            "title": o["items"][0]["title"],
            "status": o["status"],
            "amount": o["amount"],
            "signed_at": o["signed_at"],
        }
        for o in FIXED_ORDERS.values()
    ]


def random_order(order_id: str) -> dict:
    """查固定订单;命中返回副本(调用方可安全修改),未知单号返回 order_not_found。"""
    order = FIXED_ORDERS.get(order_id)
    if order is None:
        return _unknown_order(order_id)
    return {**order, "items": [dict(item) for item in order["items"]]}


def random_product(product_id: str) -> dict:
    return {
        "product_id": product_id,
        "title": random.choice(PRODUCT_TITLES),
        "price": f"¥{random.uniform(29, 899):.2f}",
        "stock": random.randint(0, 500),
        "tags": random.sample(PRODUCT_TAGS, k=2),
    }


def random_logistics(order_id: str) -> dict:
    """按固定订单状态生成确定性轨迹;事件按时间倒序(最新在前)。"""
    info = _LOGISTICS.get(order_id)
    order = FIXED_ORDERS.get(order_id)
    if info is None or order is None:
        return _unknown_order(order_id)
    stages = EVENT_STAGES[:len(info["times"])]
    events = [
        {"time": time, "status": stage, "desc": _STAGE_DESCS[stage]}
        for time, stage in reversed(list(zip(info["times"], stages)))
    ]
    return {
        "order_id": order_id,
        "carrier": info["carrier"],
        "tracking_no": info["tracking_no"],
        "events": events,
    }
