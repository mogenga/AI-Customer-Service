# evals/run_ch08_intent_eval.py
"""ch08 工单意图评估:真模型 temperature=0 直调 classify_intent 节点,不建图、不连库。

前置:.env 指向真模型。
跑:NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python evals/run_ch08_intent_eval.py
退出码:0 全过;1 有用例失败;2 评估集/参数错误。

评估集契约:evals/ch08_ticket_intent_cases.jsonl 每行 {"case_id", "user", "expect_intent"}。
D16 口径:明确要建工单/记录诉求归「订单」(直达 Agent,create_ticket 可被调用);
投诉优先仍归「投诉」(安抚话术里已有建单引导)。
"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 直接跑脚本时把仓库根加入 import 路径

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.graph.nodes.preprocess import make_classify_intent
from app.graph.state import INTENTS

CASES_PATH = Path(__file__).resolve().parent / "ch08_ticket_intent_cases.jsonl"
MIN_CASES = 10


def _load_cases() -> list[dict]:
    lines = CASES_PATH.read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    for case in cases:
        if not case.get("case_id") or not case.get("user") or case.get("expect_intent") not in INTENTS:
            raise ValueError(f"评估集字段非法: {case!r}")
    if len(cases) < MIN_CASES:
        raise ValueError(f"{CASES_PATH.name} 至少 {MIN_CASES} 条,当前 {len(cases)} 条")
    return cases


async def _run() -> int:
    try:
        cases = _load_cases()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[数据错误] {exc}")
        return 2

    settings = get_settings()
    llm = get_chat_model(settings, temperature=0)
    small_name = settings.intent_small_model or ""
    small_llm = get_chat_model(settings, temperature=0, model=small_name) if small_name else None
    node = make_classify_intent(llm, small_llm=small_llm,
                                escalation_threshold=settings.intent_escalation_threshold,
                                timeout=settings.preprocess_timeout_seconds)
    print(f"[模型] {settings.llm_model}(temperature=0);用例 {len(cases)} 条")

    passed = 0
    for case in cases:
        out = await node({"user_message": case["user"], "model_history": []})
        ok = out.get("intent") == case["expect_intent"]
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {case['case_id']} {case['user']!r} -> "
              f"intent={out.get('intent')}(期望 {case['expect_intent']},"
              f"confidence={out.get('intent_confidence')})")
    print(f"[准确率] {passed}/{len(cases)} = {100.0 * passed / len(cases):.1f}%")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(_run()))
