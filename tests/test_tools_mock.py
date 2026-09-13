# tests/test_tools_mock.py
"""mock 工具:返回随机但结构固定;延迟可归零。"""
import json

import pytest

from app.tools import ecommerce, mock_data


@pytest.fixture(autouse=True)
def _no_delay(monkeypatch):
    monkeypatch.setattr(ecommerce, "DELAY_RANGE", (0.0, 0.0))


async def test_query_order_structure():
    raw = await ecommerce.query_order.ainvoke({"order_id": "1001"})
    data = json.loads(raw)
    assert data["order_id"] == "1001"
    assert data["status"] in mock_data.ORDER_STATUSES
    assert isinstance(data["amount"], str) and data["amount"].startswith("¥")
    assert data["items"] and set(data["items"][0]) == {"title", "qty", "price"}


async def test_query_product_structure():
    data = json.loads(await ecommerce.query_product.ainvoke({"product_id": "P001"}))
    assert data["product_id"] == "P001"
    assert {"title", "price", "stock", "tags"} <= set(data)


async def test_query_logistics_structure():
    data = json.loads(await ecommerce.query_logistics.ainvoke({"order_id": "1001"}))
    assert data["order_id"] == "1001"
    assert data["carrier"] in mock_data.CARRIERS
    assert data["tracking_no"].isdigit()
    events = data["events"]
    assert 2 <= len(events) <= 5
    assert all(events[i]["time"] >= events[i + 1]["time"] for i in range(len(events) - 1))  # 逐对递减
    assert {e["status"] for e in events} <= set(mock_data.EVENT_STAGES)


async def test_tools_have_names_and_descriptions():
    for t in (ecommerce.query_order, ecommerce.query_product, ecommerce.query_logistics):
        assert t.name and t.description
        assert t.args_schema.model_json_schema()["type"] == "object"
