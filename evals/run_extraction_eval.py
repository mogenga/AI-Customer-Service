# evals/run_extraction_eval.py
"""ch03 挖矿抽取标注样例评估(TDD 例外:纯 Prompt 产出以标注比对验证)。

前置:.env 指向真模型。跑:env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY uv run python evals/run_extraction_eval.py
退出码:全过 0,有败 1。标注口径:must_keywords=抽出的该问法答案必须包含的关键词;must_not=这些主题不得被抽,只比对问法。
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.knowledge.qa_extract import extract_qa_pairs

TRANSCRIPTS = """
【对话1】用户:你们会员积分怎么算的?客服:您好,消费 1 元累计 1 积分,积分可在兑换专区换优惠券,有效期 12 个月。
【对话2】用户:我付款一直失败怎么办?客服:请先检查银行卡余额与支付限额,若用第三方支付建议更换支付方式;仍失败请提供订单号,我们人工跟进。
【对话3】用户:能便宜点吗?客服:亲,价格以页面为准,大促期间有满减活动可以关注下。
【对话4】用户:帮我查下订单到哪了。客服:好的,请提供订单号。
【对话5】用户:收货地址填错了能改吗?客服:发货前可在订单页自助修改收货地址,已发货则无法修改,可联系快递改址。
"""

# 标注:1/2/5 应抽出(关键词断言),3/4 不得产出任何对(闲聊/个性化查询)
MUST_KEYWORDS = [
    {"question_contains": "积分", "answer_contains_any": ["1 元", "1积分", "1 积分"]},
    {"question_contains": "支付失败", "answer_contains_any": ["限额", "支付方式", "余额"]},
    {"question_contains": "地址", "answer_contains_any": ["发货前", "修改"]},
]
MUST_NOT_TOPICS = ["便宜", "折扣", "讲价", "优惠", "订单号"]        # 闲聊/议价类与个性化查询不抽(「便宜」补规范同义词,对冲问法归一化逃逸)


async def main() -> int:
    llm = get_chat_model(get_settings(), temperature=0)
    pairs = await extract_qa_pairs(llm, TRANSCRIPTS)
    print(f"[抽取] 共 {len(pairs)} 对:")
    for p in pairs:
        print(f"  Q: {p['question']}\n  A: {p['answer'][:60]}")

    ok, why = True, []
    for case in MUST_KEYWORDS:
        hit = next((p for p in pairs if case["question_contains"] in p["question"]), None)
        if hit is None:
            ok = False
            why.append(f"漏抽: 应含问法「{case['question_contains']}」")
        elif not any(k in hit["answer"] for k in case["answer_contains_any"]):
            ok = False
            why.append(f"答案缺关键信息: 「{case['question_contains']}」应含 {case['answer_contains_any']}")
    blob = " ".join(p["question"] for p in pairs)  # 只扫问法:答案里合法出现的词汇(如「订单号」「优惠」)不得连坐,答案不参与 MUST_NOT
    for topic in MUST_NOT_TOPICS:
        if topic in blob:
            ok = False
            why.append(f"不该抽的主题出现: 「{topic}」(闲聊/个性化查询应过滤)")
    print(f"[{'PASS' if ok else 'FAIL'}] {'; '.join(why) or '标注比对全过'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
