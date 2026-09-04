# app/services/schemas.py
"""结构化输出 schema。后续加字段在这里加。"""
from enum import Enum

from pydantic import BaseModel, Field


class IssueType(str, Enum):
    REFUND = "退款"
    RETURN_REFUND = "退货退款"
    EXCHANGE = "换货"
    REPAIR = "维修"
    LOGISTICS = "物流问题"
    INVOICE = "发票"
    OTHER = "其他"


class AfterSalesExtraction(BaseModel):
    """售后描述提取结果。"""

    order_id: str | None = Field(
        default=None, description="订单号,未提及则整个键都不要输出;保留原有数字字母,去掉空格和标点"
    )
    issue_type: IssueType = Field(description="诉求类型")
    expected_solution: str | None = Field(
        default=None,
        description="用户期望的处理方式,简短动词短语,不超过 30 字,未提及则整个键都不要输出",
    )
