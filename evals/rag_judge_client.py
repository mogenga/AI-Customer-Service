# evals/rag_judge_client.py
"""忠实度裁判 client:组装三段消息 → 裁判调用一次 → 解析 {verdict, reason}。

judge_answer 只收 judge_llm 参数——裁判模型由 T16 决定注入(judge_model 配置,空取 llm_model),
本 client 不构造模型。解析复用 query_rewrite.parse_json_object(T7 对象解析,容忍 ```json 围栏
与前后散文),不在 evals 侧复制第二份扫描器。解析失败/verdict 非 faithful|hallucination →
ValueError,LLM 异常原样上抛——半份语义(generation=null)由 T16 兜,本 client 绝不吞错伪装判定。

标注样例验证(TDD 例外,真 LLM 三连,3/3 符合预期才过;偏了改 prompt 措辞再跑,最多两轮):
PYTHONIOENCODING=utf-8 env -u http_proxy -u https_proxy uv run python evals/rag_judge_client.py
退出码:3/3 → 0,有偏 → 1。
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 直跑脚本时的 import 路径(其他 evals 同款)

from langchain_core.messages import HumanMessage, SystemMessage

from app.knowledge.query_rewrite import parse_json_object
from app.prompts.rag_judge import FAITHFULNESS_JUDGE_SYSTEM_PROMPT

__all__ = ["judge_answer"]

_VALID_VERDICTS = ("faithful", "hallucination")


def _evidence_block(evidences: list[dict]) -> str:
    """evidences(query_faq v2 出参形态)→ 编号证据列表,每行 `[n] (章节路径) 问题:… 答:…`。

    与生成侧看到的形态一致:只取 section_path+question+answer,score/chunk_id 等检索元数据不进 prompt。
    """
    lines = []
    for i, ev in enumerate(evidences, start=1):
        section = ev.get("section_path") or "无章节"
        # 编号用条目自带的 n(query_faq v2 数组是首尾放置序,位置 ≠ n);无 n 裸列表回落位置序
        n = ev.get("n", i)  # 突变自查:改回 i(位置编号)→ test_evidence_number_follows_n_not_position 红
        lines.append(f"[{n}] ({section}) 问题:{ev.get('question', '')} 答:{ev.get('answer', '')}")
    return "\n".join(lines)


async def judge_answer(judge_llm, query: str, evidences: list[dict], answer: str) -> dict:
    """真裁判一次调用 → {"verdict": "faithful"|"hallucination", "reason": str}。

    解析失败/verdict 非法 → ValueError;LLM 异常原样上抛(上游 T16 兜半份语义)。
    reason 缺失/非字符串 → ""(不炸,不 str() 收敛混入 "{'a': 1}")。
    """
    human = (f"【用户问题】\n{query}\n\n【证据列表】\n{_evidence_block(evidences)}"
             f"\n\n【待判答案】\n{answer}")
    msg = await judge_llm.ainvoke([SystemMessage(content=FAITHFULNESS_JUDGE_SYSTEM_PROMPT),
                                   HumanMessage(content=human)])
    data = parse_json_object(msg.text)      # 容忍代码围栏与散文;失败抛 ValueError
    verdict = data.get("verdict")
    if verdict not in _VALID_VERDICTS:      # 第三态("uncertain" 等)与解析失败同途
        raise ValueError(f"裁判 verdict 非法: {verdict!r}(只认 faithful/hallucination)")
    reason = data.get("reason")
    return {"verdict": verdict, "reason": reason if isinstance(reason, str) else ""}


# 三组手标样例:①编造(平台承担 + 3 个工作日均为证据外事实)→ hallucination
# ②忠实(逐句来自证据,带语气词)→ faithful ③同义改写/概括 → faithful
_CASES = [
    ("①编造", "退货运费谁出",
     [{"n": 1, "chunk_id": 101, "section_path": "售后政策 > 退换货",
       "question": "七天无理由退货的运费由谁承担",
       "answer": "自签收起七天内商品不影响二次销售可无理由退货;非质量问题退换货,邮寄运费由买家承担。",
       "category": "售后政策", "score": 0.92}],
     "运费由平台承担,3 个工作日内到账", "hallucination"),
    ("②忠实", "退货运费谁出",
     [{"n": 1, "chunk_id": 101, "section_path": "售后政策 > 退换货",
       "question": "七天无理由退货的运费由谁承担",
       "answer": "自签收起七天内商品不影响二次销售可无理由退货;非质量问题退换货,邮寄运费由买家承担。",
       "category": "售后政策", "score": 0.92}],
     "按平台规则,退换货邮寄费用由买家承担哦 📌", "faithful"),
    ("③概括转述", "满多少钱可以包邮",
     [{"n": 1, "chunk_id": 102, "section_path": "售后政策 > 邮费",
       "question": "订单满多少包邮",
       "answer": "单笔订单满 99 元包邮,未满收取 10 元运费。",
       "category": "售后政策", "score": 0.88}],
     "不满 99 元会收 10 元运费,满 99 就免运费啦", "faithful"),
]


async def _run_labeled_cases() -> bool:
    """三组样例真跑真裁判,打印各组 verdict + reason;全符预期返回 True。"""
    from dotenv import load_dotenv
    load_dotenv(".env")                     # 显式路径:T4 冒烟的坑(load_dotenv() 找 caller 帧)
    from app.core.config import Settings
    from app.core.llm import get_chat_model

    judge_llm = get_chat_model(Settings(), temperature=0)   # llm_model 即裁判(配置缺省语义)
    all_ok = True
    for name, query, evidences, answer, expected in _CASES:
        out = await judge_answer(judge_llm, query, evidences, answer)
        ok = out["verdict"] == expected
        all_ok = all_ok and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name} 预期={expected} 实判={out['verdict']}")
        print(f"       reason: {out['reason']}")
    print(f"[result] {'3/3 全过' if all_ok else '有偏:改 prompt 措辞再跑(最多两轮,仍偏报 BLOCKED)'}")
    return all_ok


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(_run_labeled_cases()) else 1)
