# app/prompts/extraction.py
"""售后描述 → 结构化字段的提取 prompt。字段口径变更只动这个文件。"""

EXTRACTION_PROMPT_TEXT = """从下面的用户售后描述中提取固定字段。

字段定义:
- order_id:订单号。仅当用户明确提到订单号/单号时提取原值(保留原有数字字母,去掉空格和标点);未提及则为 null
- issue_type:诉求类型,只能取以下七个值之一:退款、退货退款、换货、维修、物流问题、发票、其他
- expected_solution:期望方案,不超过 30 字概括用户期望的处理方式;用户未明确表达期望则为 null

判定规则:
- 只要求退钱不退货 → 退款;需要退回商品 → 退货退款
- 只催件、报少件/破损/未收到但未要求退款 → 物流问题;若同时明确提出退款/退货要求,以用户的处理要求为准
- 无法归入前六类 → 其他

示例:
描述:我那个 2025091200456 的订单,尺码买大了,想换个小码
结果:{{"order_id": "2025091200456", "issue_type": "换货", "expected_solution": "换小一码"}}

描述:东西还没到,都十天了,我要退款
结果:{{"order_id": null, "issue_type": "退款", "expected_solution": "退款"}}

描述:发票开错了,抬头写成了个人,帮忙改一下
结果:{{"order_id": null, "issue_type": "发票", "expected_solution": "重开发票,改成公司抬头"}}

用户售后描述:
{text}"""

from langchain_core.prompts import ChatPromptTemplate


def build_extraction_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("human", EXTRACTION_PROMPT_TEXT)])
