# evals/run_ch07_eval.py
"""ch07 摘要提示词评估:真模型 temperature=0 直接驱动 SUMMARY_SYSTEM_PROMPT,不建图、不连库。

前置:.env 指向真模型。评估对象是提示词契约(spec §5):逐例组
[System(SUMMARY_SYSTEM_PROMPT), Human(旧梗概背景段 + 批次渲染文本)],
批次文本按 summarizer 口径拼「用户:/客服:/工具:」行。
跑:NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python evals/run_ch07_eval.py --summary-only
退出码:0 全过或基线 SKIP;1 有用例失败;2 评估集/参数错误。

基线语义(沿 ch06 runner):SUMMARY_SYSTEM_PROMPT 尚未落地时,打印
`SKIP: app.services.summarizer.SUMMARY_SYSTEM_PROMPT 未实现` 并退出 0
——评估集先落盘,实现完成后由同一脚本判红绿。

评估集契约(spec §6):
  {"case_id", "old_summary"(可空), "turns": [{"role": "user"|"assistant"|"tool", "text"}],
   "expect_contains": [...], "forbid_contains": [...], "min_chars", "max_chars"}
"""
import argparse
import asyncio
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 直接跑脚本时把仓库根加入 import 路径

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.config import get_settings
from app.core.llm import get_chat_model

EVAL_DIR = Path(__file__).resolve().parent
CASES_PATH = EVAL_DIR / "ch07_summary_cases.jsonl"

MIN_CASES = 8   # spec §6:≥8 条带标注的合成会话批次
VALID_ROLES = {"user", "assistant", "tool"}
_ROLE_PREFIX = {"user": "用户", "assistant": "客服", "tool": "工具"}
CASE_FIELDS = {"case_id", "old_summary", "turns", "expect_contains", "forbid_contains",
               "min_chars", "max_chars"}
SUMMARIZER_MODULE = "app.services.summarizer"


class DataError(Exception):
    """评估集字段缺失/类型不符:属数据错误,不参与模型红绿判定。"""


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise DataError(f"评估集不存在: {path}")
    cases: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataError(f"{path.name}:{lineno} 不是合法 JSON: {exc}") from exc
            if not isinstance(case, dict):
                raise DataError(f"{path.name}:{lineno} 顶层必须是对象")
            cases.append(case)
    return cases


def _is_str_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) and item for item in value)


def _validate_cases(cases: list[dict]) -> None:
    if len(cases) < MIN_CASES:
        raise DataError(f"{CASES_PATH.name} 至少 {MIN_CASES} 条,当前 {len(cases)} 条")
    seen: set[str] = set()
    for case in cases:
        missing = CASE_FIELDS - case.keys()
        if missing:
            raise DataError(f"summary case 缺字段 {sorted(missing)}: {case.get('case_id')!r}")
        extra = case.keys() - CASE_FIELDS
        if extra:
            raise DataError(f"{case['case_id']}: 未知字段 {sorted(extra)}")
        case_id = case["case_id"]
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise DataError(f"summary case_id 缺失/重复: {case_id!r}")
        seen.add(case_id)
        if not isinstance(case["old_summary"], str):
            raise DataError(f"{case_id}: old_summary 必须是字符串(可空)")
        turns = case["turns"]
        if not isinstance(turns, list) or not turns:
            raise DataError(f"{case_id}: turns 必须是非空数组")
        for turn in turns:
            if not isinstance(turn, dict) or {"role", "text"} - turn.keys():
                raise DataError(f"{case_id}: 每轮必须含 role/text: {turn!r}")
            if turn.keys() - {"role", "text"}:
                raise DataError(f"{case_id}: 未知轮次字段 {sorted(turn.keys() - {'role', 'text'})}")
            # 先卡 str:非字符串(数字/列表等)不可哈希,直接查 set 会抛 TypeError
            # 而不是落入 DataError 的「退出码 2」契约。
            if not isinstance(turn["role"], str) or turn["role"] not in VALID_ROLES:
                raise DataError(f"{case_id}: role 非法 {turn['role']!r}")
            if not isinstance(turn["text"], str) or not turn["text"].strip():
                raise DataError(f"{case_id}: text 必须是非空字符串")
        if not _is_str_list(case["expect_contains"]):
            raise DataError(f"{case_id}: expect_contains 必须是字符串数组(可空)")
        if not _is_str_list(case["forbid_contains"]):
            raise DataError(f"{case_id}: forbid_contains 必须是字符串数组(可空)")
        for key in ("min_chars", "max_chars"):
            if not isinstance(case[key], int) or isinstance(case[key], bool) or case[key] < 0:
                raise DataError(f"{case_id}: {key} 必须是 ≥0 的整数")
        if case["min_chars"] > case["max_chars"]:
            raise DataError(f"{case_id}: min_chars {case['min_chars']} > max_chars {case['max_chars']}")


def _load_prompt() -> str | None:
    """取提示词;目标模块自身缺失或常量缺席 → None(基线 SKIP)。

    与 ch06 同口径:只把「目标模块自身缺失」当未实现,模块内部依赖缺失等真问题照常抛栈。
    """
    try:
        module = importlib.import_module(SUMMARIZER_MODULE)
    except ModuleNotFoundError as exc:
        missing_name = exc.name or ""
        if SUMMARIZER_MODULE == missing_name or SUMMARIZER_MODULE.startswith(f"{missing_name}."):
            return None
        raise
    prompt = getattr(module, "SUMMARY_SYSTEM_PROMPT", None)
    if not isinstance(prompt, str) or not prompt.strip():
        return None
    return prompt


def _batch_text(turns: list[dict]) -> str:
    """批次渲染口径与 summarizer 收到的 batch_text 一致:逐行「用户:/客服:/工具:」。"""
    return "\n".join(f"{_ROLE_PREFIX[turn['role']]}: {turn['text']}" for turn in turns)


def _build_messages(prompt: str, case: dict) -> list:
    """与 Summarizer._run 的组 prompt 代码路径逐字对齐(spec §5)。"""
    old_summary = case["old_summary"]
    background = ("【旧梗概(背景,勿复述)】\n" + old_summary + "\n\n" if old_summary else "")
    return [
        SystemMessage(content=prompt),
        HumanMessage(content=background + "【待压缩对话】\n" + _batch_text(case["turns"])),
    ]


async def _summarize(llm, prompt: str, case: dict, timeout: float) -> str:
    resp = await asyncio.wait_for(llm.ainvoke(_build_messages(prompt, case)), timeout=timeout)
    raw = getattr(resp, "content", resp)
    return (raw if isinstance(raw, str) else str(raw)).strip()


async def _run_cases(llm, prompt: str, cases: list[dict], timeout: float) -> bool:
    passed = 0
    for case in cases:
        text, error = "", None
        try:
            text = await _summarize(llm, prompt, case, timeout)
        except Exception as exc:      # noqa: BLE001 — 单例异常记 FAIL,评估继续跑完
            error = repr(exc)

        missing = [key for key in case["expect_contains"] if key not in text]
        hit_forbidden = [key for key in case["forbid_contains"] if key in text]
        length_ok = case["min_chars"] <= len(text) <= case["max_chars"]
        ok = not missing and not hit_forbidden and length_ok and error is None
        passed += ok

        detail = f"长度 {len(text)}(需 {case['min_chars']}..{case['max_chars']})"
        detail += ";必含 " + ("全中" if not missing else f"缺 {missing}")
        if hit_forbidden:
            detail += f";禁现命中 {hit_forbidden}"
        if error:
            detail += f";异常={error}"
        print(f"[{'PASS' if ok else 'FAIL'}] {case['case_id']} -> {detail}")
        print(f"    摘要: {text}")
    total = len(cases)
    print(f"PASS {passed}/{total}")
    return passed == total


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ch07 摘要提示词评估(真模型 temperature=0)")
    parser.add_argument("--summary-only", action="store_true",
                        help="只跑摘要提示词评估(当前唯一模式,沿 ch06 接口形制)")
    return parser.parse_args(argv)


async def _run(_args: argparse.Namespace) -> int:
    try:
        cases = _read_jsonl(CASES_PATH)
        _validate_cases(cases)
    except DataError as exc:
        print(f"[数据错误] {exc}")
        return 2

    prompt = _load_prompt()
    if prompt is None:
        print(f"SKIP: {SUMMARIZER_MODULE}.SUMMARY_SYSTEM_PROMPT 未实现")
        print("基线占位(摘要提示词评估):实现落地后重跑本脚本;当前不判红,退出 0。")
        print(f"评估集已就绪: summary {len(cases)} 条")
        return 0

    settings = get_settings()
    llm = get_chat_model(settings, temperature=0)
    print(f"[模型] {settings.llm_model}(temperature=0);用例 {len(cases)} 条")
    ok = await _run_cases(llm, prompt, cases, settings.summary_timeout_seconds)
    print(f"[结果] {'PASS(退出 0)' if ok else 'FAIL(退出 1)'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_run(_parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
