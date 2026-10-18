# evals/run_ch06_eval.py
"""ch06 分流器评估:指代消解 + 八类意图 + Query 扩写(真模型直调节点,不建图、不连库)。

前置:.env 指向真模型;意图/指代/扩写三处统一 `get_chat_model(settings, temperature=0)`。
跑:NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python evals/run_ch06_eval.py [--intent-only|--expand-only]
退出码:0 全过或基线 SKIP;1 有用例失败;2 评估集/参数错误。

基线语义(Task 1):实现模块尚未落地时,打印 `SKIP: <模块>.<符号> 未实现` 并退出 0
——评估集先落盘,实现完成后由同一脚本判红绿。逐轮打印 PASS/FAIL,汇总意图准确率、
指代补全通过数、JSON 解析成功率与扩写条数。

评估集契约(spec §10):
  intent cases: {"case_id", "turns": [{"user", "expect_intent", "expect_resolved_contains"?}]}
  expand cases: {"case_id", "user", "order_summary", "min_queries", "expect_any": [...]}
"""
import argparse
import asyncio
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 直接跑脚本时把仓库根加入 import 路径

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.knowledge.query_rewrite import parse_json_object

EVAL_DIR = Path(__file__).resolve().parent
INTENT_CASES_PATH = EVAL_DIR / "ch06_intent_cases.jsonl"
EXPAND_CASES_PATH = EVAL_DIR / "ch06_expand_cases.jsonl"

MIN_INTENT_GROUPS = 12   # spec §10:≥12 组多轮用例
MIN_EXPAND_CASES = 8     # spec §10:≥8 条售后扩写样例

VALID_INTENTS = {"商品咨询", "退款退货", "物流", "订单", "售后", "投诉", "闲聊", "其他"}

# 本任务 runner 依赖的「实现后」符号:顺序即基线 SKIP 的报错顺序。
# 按 flag 收窄:--intent-only 不要求 expand_query,--expand-only 不要求 preprocess 两件。
INTENT_SYMBOLS = [
    ("app.graph.nodes.preprocess", "make_resolve_ctx"),
    ("app.graph.nodes.preprocess", "make_classify_intent"),
]
EXPAND_SYMBOLS = [("app.knowledge.query_expand", "expand_query")]

# 多轮历史里补的客服一句话:不含任何实体(订单号/商品名),避免给指代消解递假线索
_NEUTRAL_AI_REPLY = "好的,我帮您看看。"


class DataError(Exception):
    """评估集字段缺失/类型不符:属数据错误,不参与模型红绿判定。"""


class _RawCollector(AsyncCallbackHandler):
    """收集 LLM 原始输出文本:JSON 解析成功率要按原始串统计,不看节点兜底后的结果。"""

    def __init__(self) -> None:
        self.raw: list[str] = []

    async def on_llm_end(self, response, **kwargs) -> None:  # noqa: ANN001 — LangChain 回调签名
        for generations in response.generations:
            for generation in generations:
                text = getattr(generation, "text", None)
                if not isinstance(text, str) or not text:
                    message = getattr(generation, "message", None)
                    content = getattr(message, "content", "") if message is not None else ""
                    text = content if isinstance(content, str) else str(content)
                self.raw.append(text)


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


def _validate_intent_cases(cases: list[dict]) -> None:
    if len(cases) < MIN_INTENT_GROUPS:
        raise DataError(f"{INTENT_CASES_PATH.name} 至少 {MIN_INTENT_GROUPS} 组,当前 {len(cases)} 组")
    seen: set[str] = set()
    for case in cases:
        missing = {"case_id", "turns"} - case.keys()
        if missing:
            raise DataError(f"intent case 缺字段 {sorted(missing)}: {case}")
        case_id = case["case_id"]
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise DataError(f"intent case_id 缺失/重复: {case_id!r}")
        seen.add(case_id)
        if not isinstance(case["turns"], list) or not case["turns"]:
            raise DataError(f"{case_id}: turns 必须是非空数组")
        for turn in case["turns"]:
            if not isinstance(turn, dict) or {"user", "expect_intent"} - turn.keys():
                raise DataError(f"{case_id}: 每轮必须含 user/expect_intent: {turn}")
            if not isinstance(turn["user"], str) or not turn["user"].strip():
                raise DataError(f"{case_id}: user 必须是非空字符串")
            if turn["expect_intent"] not in VALID_INTENTS:
                raise DataError(f"{case_id}: expect_intent 非法 {turn['expect_intent']!r}")
            extra = turn.keys() - {"user", "expect_intent", "expect_resolved_contains"}
            if extra:
                raise DataError(f"{case_id}: 未知轮次字段 {sorted(extra)}")
            want = turn.get("expect_resolved_contains")
            if want is not None and (not isinstance(want, str) or not want):
                raise DataError(f"{case_id}: expect_resolved_contains 必须是非空字符串")


def _validate_expand_cases(cases: list[dict]) -> None:
    if len(cases) < MIN_EXPAND_CASES:
        raise DataError(f"{EXPAND_CASES_PATH.name} 至少 {MIN_EXPAND_CASES} 条,当前 {len(cases)} 条")
    seen: set[str] = set()
    for case in cases:
        missing = {"case_id", "user", "order_summary", "min_queries", "expect_any"} - case.keys()
        if missing:
            raise DataError(f"expand case 缺字段 {sorted(missing)}: {case}")
        case_id = case["case_id"]
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise DataError(f"expand case_id 缺失/重复: {case_id!r}")
        seen.add(case_id)
        if not isinstance(case["user"], str) or not case["user"].strip():
            raise DataError(f"{case_id}: user 必须是非空字符串")
        if not isinstance(case["order_summary"], str):
            raise DataError(f"{case_id}: order_summary 必须是字符串")
        if not isinstance(case["min_queries"], int) or case["min_queries"] < 1:
            raise DataError(f"{case_id}: min_queries 必须是 ≥1 的整数")
        expect_any = case["expect_any"]
        if (not isinstance(expect_any, list) or not expect_any
                or not all(isinstance(k, str) and k for k in expect_any)):
            raise DataError(f"{case_id}: expect_any 必须是非空字符串数组")


def _check_impls(mode: str) -> tuple[dict, str | None]:
    """按 mode 尝试导入实现符号;任一缺失返回 (空, '模块.符号')。

    只把「目标模块自身缺失」当未实现(ModuleNotFoundError.name 是模块名或其前缀);
    模块内部依赖缺失/语法错等真问题照常抛栈,不伪装成基线 SKIP。
    """
    required = INTENT_SYMBOLS if mode == "intent" else EXPAND_SYMBOLS if mode == "expand" else (
        INTENT_SYMBOLS + EXPAND_SYMBOLS)
    impls: dict = {}
    for module_name, symbol in required:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            missing_name = exc.name or ""
            if module_name == missing_name or module_name.startswith(f"{missing_name}."):
                return {}, f"{module_name}.{symbol}"
            raise
        fn = getattr(module, symbol, None)
        if fn is None:
            return {}, f"{module_name}.{symbol}"
        impls[symbol] = fn
    return impls, None


def _is_json_object(raw: str) -> bool:
    try:
        parse_json_object(raw)   # 复用 ch04 公开扫描器(容忍围栏/前后散文),不复制第二份
    except ValueError:
        return False
    return True


def _print_skip(missing: str, mode: str, intent_count: int, expand_count: int) -> int:
    scope = {"intent": "意图+指代", "expand": "扩写"}.get(mode, "意图+指代+扩写")
    print(f"SKIP: {missing} 未实现")
    print(f"基线占位({scope}评估):实现落地后重跑本脚本;当前不判红,退出 0。")
    counts = []
    if mode in ("all", "intent"):
        counts.append(f"intent {intent_count} 组")
    if mode in ("all", "expand"):
        counts.append(f"expand {expand_count} 条")
    print(f"评估集已就绪: {' / '.join(counts)}")
    return 0


def _build_llms(settings):
    """主模型 + 可选意图小模型;两者都挂同一个原始输出收集器(JSON 解析成功率按调用统计)。"""
    collector = _RawCollector()
    llm = get_chat_model(settings, temperature=0).with_config(callbacks=[collector])
    small_name = getattr(settings, "intent_small_model", "") or ""
    small_llm = None
    if small_name:
        small_llm = get_chat_model(settings, temperature=0, model=small_name).with_config(
            callbacks=[collector])
    return llm, small_llm, collector


def _json_call_stats(raw_calls: list[str]) -> str:
    """原始输出按 LLM 调用计 JSON 解析成功率(不是按轮:一轮可能两次调用)。"""
    if not raw_calls:
        return "JSON 解析成功率 N/A(无调用)"
    ok = sum(_is_json_object(text) for text in raw_calls)
    return f"JSON 解析成功率 {100.0 * ok / len(raw_calls):.1f}%({ok}/{len(raw_calls)})"


def _build_node(factory, label: str, **kwargs):
    """建节点工厂;工厂签名与 runner 约定不符(TypeError)时打印 FAIL 行并返回 None,
    让中间的半实现态(Task 3 已落、Task 4 未落)也走红而不是抛栈。"""
    try:
        return factory(**kwargs)
    except TypeError as exc:
        print(f"[FAIL] 构建 {label} 失败(签名与 runner 约定不符): {exc}")
        return None


async def _run_intent_cases(impls: dict, llm, small_llm, collector: _RawCollector,
                            settings, cases: list[dict]) -> bool:
    timeout = getattr(settings, "preprocess_timeout_seconds", 15.0)
    threshold = getattr(settings, "intent_escalation_threshold", 0.6)
    # 工厂只建一次:节点无状态,每轮复用同实例
    resolve_node = _build_node(impls["make_resolve_ctx"], "make_resolve_ctx", llm=llm, timeout=timeout)
    classify_node = _build_node(impls["make_classify_intent"], "make_classify_intent",
                                llm=llm, small_llm=small_llm,
                                escalation_threshold=threshold, timeout=timeout)
    if resolve_node is None or classify_node is None:
        return False

    raw_start = len(collector.raw)
    total = intent_ok = turn_ok = 0
    resolved_checked = resolved_ok = 0
    for case in cases:
        messages: list = []      # 本组累积的对话历史(用户原话 + 中性客服回执)
        for idx, turn in enumerate(case["turns"], 1):
            raw_mark = len(collector.raw)
            state = {"user_message": turn["user"], "messages": list(messages)}
            resolved, intent, error = "", None, None
            try:
                resolve_out = await resolve_node(state)
                resolved = resolve_out.get("resolved_question") or ""
                classify_out = await classify_node({**state, "resolved_question": resolved})
                intent = classify_out.get("intent")
            except Exception as exc:      # noqa: BLE001 — 评估继续跑完,单轮异常记 FAIL
                error = repr(exc)

            expected = turn["expect_intent"]
            want = turn.get("expect_resolved_contains")
            turn_intent_ok = intent == expected
            turn_resolved_ok = True
            if want:
                resolved_checked += 1
                turn_resolved_ok = want in resolved
                resolved_ok += turn_resolved_ok

            total += 1
            intent_ok += turn_intent_ok
            passed = turn_intent_ok and turn_resolved_ok and error is None
            turn_ok += passed

            detail = f"intent={intent}(期望 {expected})"
            if want:
                detail += f" resolved={resolved!r}(需含 {want!r})"
            elif resolved and resolved != turn["user"]:
                detail += f" resolved={resolved!r}"    # 无断言也给补全结果,便于调 prompt
            json_calls = collector.raw[raw_mark:]
            detail += " json=" + ("N/A" if not json_calls
                                  else "OK" if all(_is_json_object(t) for t in json_calls) else "BAD")
            if error:
                detail += f" 异常={error}"
            print(f"[{'PASS' if passed else 'FAIL'}] {case['case_id']}#{idx} "
                  f"{turn['user']!r} -> {detail}")

            messages.append(HumanMessage(content=turn["user"]))
            messages.append(AIMessage(content=_NEUTRAL_AI_REPLY))

    intent_rate = 100.0 * intent_ok / total if total else 0.0
    resolved_part = (f"指代补全 {resolved_ok}/{resolved_checked}"
                     if resolved_checked else "指代补全 无需检查")
    print(f"[意图] 轮次 {turn_ok}/{total} 通过;意图准确率 {intent_rate:.1f}%({intent_ok}/{total});"
          f"{resolved_part};{_json_call_stats(collector.raw[raw_start:])}")
    return turn_ok == total


async def _run_expand_cases(impls: dict, llm, collector: _RawCollector,
                            settings, cases: list[dict]) -> bool:
    max_queries = getattr(settings, "after_sales_max_queries", 4)
    expand_query = impls["expand_query"]
    raw_start = len(collector.raw)
    passed_count = 0
    query_total = 0
    for case in cases:
        raw_mark = len(collector.raw)
        queries: list[str] = []
        error = None
        try:
            result = await expand_query(
                llm, case["user"], order_summary=case["order_summary"], max_queries=max_queries)
            queries = [q for q in result if isinstance(q, str) and q.strip()] \
                if isinstance(result, list) else []
        except Exception as exc:          # noqa: BLE001 — 与节点降级契约对齐:单条异常记 FAIL
            error = repr(exc)

        count_ok = len(queries) >= case["min_queries"]
        upper_ok = len(queries) <= max_queries
        keyword_ok = any(k in q for q in queries for k in case["expect_any"])
        passed = count_ok and upper_ok and keyword_ok and error is None

        passed_count += passed
        query_total += len(queries)
        json_calls = collector.raw[raw_mark:]
        detail = (f"扩写 {len(queries)} 条(需 ≥{case['min_queries']} 且 ≤{max_queries});"
                  f"关键词 {'命中' if keyword_ok else '未命中'}{case['expect_any']};"
                  f"json=" + ("N/A" if not json_calls
                              else "OK" if all(_is_json_object(t) for t in json_calls) else "BAD"))
        if error:
            detail += f" 异常={error}"
        print(f"[{'PASS' if passed else 'FAIL'}] {case['case_id']} {case['user']!r} -> {detail}")
        for n, query in enumerate(queries, 1):
            print(f"    {n}. {query}")

    total = len(cases)
    avg = query_total / total if total else 0.0
    print(f"[扩写] 条数 {passed_count}/{total} 通过;平均 {avg:.1f} 条/例;"
          f"{_json_call_stats(collector.raw[raw_start:])}")
    return passed_count == total


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ch06 分流器评估(指代消解/意图/扩写)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--intent-only", action="store_true", help="只跑意图+指代评估")
    group.add_argument("--expand-only", action="store_true", help="只跑 Query 扩写评估")
    return parser.parse_args(argv)


async def _run(args: argparse.Namespace) -> int:
    mode = "intent" if args.intent_only else "expand" if args.expand_only else "all"

    try:
        intent_cases = _read_jsonl(INTENT_CASES_PATH) if mode in ("all", "intent") else []
        expand_cases = _read_jsonl(EXPAND_CASES_PATH) if mode in ("all", "expand") else []
        if mode in ("all", "intent"):
            _validate_intent_cases(intent_cases)
        if mode in ("all", "expand"):
            _validate_expand_cases(expand_cases)
    except DataError as exc:
        print(f"[数据错误] {exc}")
        return 2

    impls, missing = _check_impls(mode)
    if missing:
        return _print_skip(missing, mode, len(intent_cases), len(expand_cases))

    settings = get_settings()
    llm, small_llm, collector = _build_llms(settings)
    print(f"[模型] {settings.llm_model}(temperature=0)"
          + (f";意图小模型 {settings.intent_small_model}" if small_llm is not None else ""))

    ok = True
    if mode in ("all", "intent"):
        ok &= await _run_intent_cases(impls, llm, small_llm, collector, settings, intent_cases)
    if mode in ("all", "expand"):
        ok &= await _run_expand_cases(impls, llm, collector, settings, expand_cases)
    print(f"[结果] {'PASS(退出 0)' if ok else 'FAIL(退出 1)'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_run(_parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
