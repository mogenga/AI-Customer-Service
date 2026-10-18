# app/tools/ecommerce.py
"""三个 mock 查询工具:订单/物流为固定演示数据(1001/1002/1003),商品随机;不接真实 API、不建表。"""
import asyncio
import json
import random

from langchain_core.tools import tool

from app.tools import mock_data

DELAY_RANGE = (0.2, 0.6)  # 模拟真实 API 延迟,让 SSE 工具状态帧肉眼可见;测试置 (0, 0)


@tool
async def query_order(order_id: str) -> str:
    """查询订单信息(状态、金额、商品明细)。用户询问订单状态或明细时调用。
    Args:
      order_id: 订单号,可选 1001 / 1002 / 1003
    """
    await asyncio.sleep(random.uniform(*DELAY_RANGE))
    return json.dumps(mock_data.random_order(order_id), ensure_ascii=False)


@tool
async def query_product(product_id: str) -> str:
    """查询商品信息(标题、价格、库存、标签)。用户询问商品详情时调用。
    Args:
      product_id: 商品编号,如 P001
    """
    await asyncio.sleep(random.uniform(*DELAY_RANGE))
    return json.dumps(mock_data.random_product(product_id), ensure_ascii=False)


@tool
async def query_logistics(order_id: str) -> str:
    """查询订单物流进度(承运商、运单号、轨迹事件)。用户询问「到哪了/什么时候到」时调用。
    Args:
      order_id: 订单号,可选 1001 / 1002 / 1003
    """
    await asyncio.sleep(random.uniform(*DELAY_RANGE))
    return json.dumps(mock_data.random_logistics(order_id), ensure_ascii=False)
