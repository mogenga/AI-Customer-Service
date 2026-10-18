# tests/test_tools_mock.py
"""固定订单 mock:1001/1002/1003 确定性;商品仍随机;延迟可归零。"""
import json

import pytest

from app.tools import ecommerce, mock_data

ORDER_FIELDS = {"order_id", "status", "amount", "items", "created_at", "signed_at"}
CARD_FIELDS = {"order_id", "title", "status", "amount", "signed_at"}

EXPECTED = {
    "1001": {
        "status": "已签收", "title": "真无线降噪耳机", "qty": 1,
        "price": "¥599.00", "amount": "¥599.00",
        "created_at": "2026-10-08 10:24", "signed_at": "2026-10-10 14:30",
    },
    "1002": {
        "status": "运输中", "title": "104键机械键盘", "qty": 2,
        "price": "¥329.00", "amount": "¥658.00",
        "created_at": "2026-10-14 19:05", "signed_at": None,
    },
    "1003": {
        "status": "待发货", "title": "316不锈钢保温杯", "qty": 1,
        "price": "¥89.90", "amount": "¥89.90",
        "created_at": "2026-10-16 09:12", "signed_at": None,
    },
}

EXPECTED_CARRIERS = {"1001": "顺丰速运", "1002": "中通快递", "1003": "京东物流"}
EXPECTED_STAGE_COUNTS = {"1001": 5, "1002": 3, "1003": 1}


@pytest.fixture(autouse=True)
def _no_delay(monkeypatch):
    monkeypatch.setattr(ecommerce, "DELAY_RANGE", (0.0, 0.0))


@pytest.mark.parametrize("order_id", ["1001", "1002", "1003"])
def test_random_order_fixed_fields(order_id):
    data = mock_data.random_order(order_id)
    exp = EXPECTED[order_id]
    assert set(data) == ORDER_FIELDS
    assert data["order_id"] == order_id
    assert data["status"] == exp["status"]
    assert data["status"] in mock_data.ORDER_STATUSES
    assert data["amount"] == exp["amount"]
    assert data["created_at"] == exp["created_at"]
    assert data["signed_at"] == exp["signed_at"]
    assert data["items"] == [{"title": exp["title"], "qty": exp["qty"], "price": exp["price"]}]


@pytest.mark.parametrize("order_id", ["1001", "1002", "1003"])
def test_random_order_is_deterministic(order_id):
    assert mock_data.random_order(order_id) == mock_data.random_order(order_id)


def test_random_order_returns_copy_not_shared_state():
    first = mock_data.random_order("1001")
    first["status"] = "被改了"
    first["items"][0]["title"] = "被改了"
    again = mock_data.random_order("1001")
    assert again["status"] == "已签收"
    assert again["items"][0]["title"] == "真无线降噪耳机"


def test_list_orders_cards():
    cards = mock_data.list_orders()
    assert len(cards) == 3
    assert [c["order_id"] for c in cards] == ["1001", "1002", "1003"]
    for card in cards:
        assert set(card) == CARD_FIELDS
        exp = EXPECTED[card["order_id"]]
        assert card["title"] == exp["title"]
        assert card["status"] == exp["status"]
        assert card["amount"] == exp["amount"]
        assert card["signed_at"] == exp["signed_at"]
    assert mock_data.list_orders() == cards


@pytest.mark.parametrize("lookup", [mock_data.random_order, mock_data.random_logistics])
def test_unknown_order_returns_not_found(lookup):
    assert lookup("9999") == {"error": "order_not_found", "order_id": "9999"}


async def test_query_order_fixed_and_deterministic():
    first = await ecommerce.query_order.ainvoke({"order_id": "1001"})
    second = await ecommerce.query_order.ainvoke({"order_id": "1001"})
    assert first == second
    data = json.loads(first)
    assert data["status"] == "已签收"
    assert data["signed_at"] == "2026-10-10 14:30"
    assert data["items"] == [{"title": "真无线降噪耳机", "qty": 1, "price": "¥599.00"}]


async def test_query_order_unknown_returns_error():
    data = json.loads(await ecommerce.query_order.ainvoke({"order_id": "9999"}))
    assert data == {"error": "order_not_found", "order_id": "9999"}


async def test_query_product_structure():
    data = json.loads(await ecommerce.query_product.ainvoke({"product_id": "P001"}))
    assert data["product_id"] == "P001"
    assert {"title", "price", "stock", "tags"} <= set(data)


@pytest.mark.parametrize("order_id", ["1001", "1002", "1003"])
def test_random_logistics_deterministic_events(order_id):
    first = mock_data.random_logistics(order_id)
    assert first == mock_data.random_logistics(order_id)
    assert first["order_id"] == order_id
    assert first["carrier"] == EXPECTED_CARRIERS[order_id]
    assert first["carrier"] in mock_data.CARRIERS
    assert isinstance(first["tracking_no"], str) and first["tracking_no"]
    events = first["events"]
    reached = mock_data.EVENT_STAGES[:EXPECTED_STAGE_COUNTS[order_id]]
    assert [e["status"] for e in events] == list(reversed(reached))
    assert all(e["status"] in mock_data.EVENT_STAGES for e in events)
    assert all(e["time"] and e["desc"] for e in events)
    assert all(events[i]["time"] > events[i + 1]["time"] for i in range(len(events) - 1))


async def test_query_logistics_unknown_returns_error():
    data = json.loads(await ecommerce.query_logistics.ainvoke({"order_id": "9999"}))
    assert data == {"error": "order_not_found", "order_id": "9999"}


async def test_tools_have_names_and_descriptions():
    for t in (ecommerce.query_order, ecommerce.query_product, ecommerce.query_logistics):
        assert t.name and t.description
        assert t.args_schema.model_json_schema()["type"] == "object"
