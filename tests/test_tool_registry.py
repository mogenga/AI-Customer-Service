# tests/test_tool_registry.py
"""ToolRegistry:校验/权限/超时/重试/审计/未知工具;核心不变式——execute 永不抛出,总产 ToolMessage。"""
import asyncio
import json

from langchain_core.tools import tool

from app.tools.catalog import ToolSpec
from app.tools.registry import ToolRegistry

CALL = {"id": "call_x", "name": "ok_tool", "args": {"q": "hi"}}


@tool
async def ok_tool(q: str) -> str:
    """正常工具。Args: q: 任意词"""
    return f"结果-{q}"


@tool
async def slow_tool(q: str) -> str:
    """慢工具。Args: q: 任意词"""
    await asyncio.sleep(5)
    return "太慢"


flaky_state = {"calls": 0}


@tool
async def flaky_tool(q: str) -> str:
    """第一次炸第二次成。Args: q: 任意词"""
    if flaky_state["calls"] == 0:
        flaky_state["calls"] += 1
        raise ConnectionError("抖动")     # ch08 D5:只有暂时性故障重试
    return "恢复"


def _reg(tools, **kw) -> ToolRegistry:
    return ToolRegistry(tools, timeout_seconds=0.2,
                        max_retries=kw.get("max_retries", 2), retry_delay_seconds=0.0)


async def test_ok():
    msg, ok = await _reg([ok_tool]).execute(CALL)
    assert ok is True and msg.content == "结果-hi" and msg.tool_call_id == "call_x"


async def test_invalid_args_no_retry():
    attempts = {"n": 0}

    @tool
    async def counting(q: str) -> str:
        """计数。Args: q: 任意词"""
        attempts["n"] += 1
        return "x"

    msg, ok = await _reg([counting]).execute({"id": "c", "name": "counting", "args": {"wrong_param": 1}})
    assert ok is False and attempts["n"] == 0          # schema 校验在进函数前拦下,不重试
    assert json.loads(msg.content)["error"] == "invalid_args"
    assert msg.tool_call_id == "c"


async def test_failure_retries_then_gives_up():
    attempts = {"n": 0}

    @tool
    async def always(q: str) -> str:
        """必炸计数。Args: q: 任意词"""
        attempts["n"] += 1
        raise ConnectionError("boom")

    msg, ok = await _reg([always], max_retries=2).execute({"id": "c", "name": "always", "args": {"q": "x"}})
    assert ok is False and attempts["n"] == 3          # 暂时性故障:首次 + 2 重试
    assert json.loads(msg.content)["error"] == "tool_failed"


async def test_timeout_treated_as_failure():
    msg, ok = await _reg([slow_tool], max_retries=1).execute({"id": "c", "name": "slow_tool", "args": {"q": "x"}})
    assert ok is False and json.loads(msg.content)["error"] == "timeout"


async def test_flaky_recovers_on_retry():
    flaky_state["calls"] = 0
    msg, ok = await _reg([flaky_tool], max_retries=2).execute({"id": "c", "name": "flaky_tool", "args": {"q": "x"}})
    assert ok is True and msg.content == "恢复"


async def test_unknown_tool():
    msg, ok = await _reg([ok_tool]).execute({"id": "c", "name": "no_such_tool", "args": {}})
    assert ok is False and json.loads(msg.content)["error"] == "unknown_tool"
    assert "不存在" in json.loads(msg.content)["detail"]     # ensure_ascii=False:中文原样可读


async def test_none_id_does_not_raise():
    # provider(本地/vLLM/Ollama、ToolCallChunk 合并)可能给 id=None;ToolMessage(tool_call_id=None) 会炸穿"永不抛出"
    msg, ok = await _reg([ok_tool]).execute({"name": "ok_tool", "args": {"q": "hi"}, "id": None})
    assert ok is True and msg.tool_call_id == ""


# ── ch04 T10:per-tool 超时预算(389b2fa ①⑤:query_faq 20s,其余回落默认)──


@tool
async def medium_tool(q: str) -> str:
    """0.3s:慢于本文件默认超时 0.2s、快于 override 放宽值。Args: q: 任意词"""
    await asyncio.sleep(0.3)
    return "刚好赶上"


async def test_tool_timeout_override_hit():
    # timeouts 命中:默认 0.2s 撑不住 0.3s 工具,per-tool override 放宽到 1s → 成功(用了 override 值)
    reg = ToolRegistry([medium_tool], timeout_seconds=0.2, max_retries=0,
                       retry_delay_seconds=0.0, timeouts={"medium_tool": 1.0})
    msg, ok = await reg.execute({"id": "c", "name": "medium_tool", "args": {"q": "x"}})
    assert ok is True and msg.content == "刚好赶上"


async def test_tool_timeout_fallback_default():
    # timeouts 里只有别的工具的名字 → 回退默认 timeout_seconds:0.3s 工具被 0.2s 兜成 timeout
    reg = ToolRegistry([medium_tool], timeout_seconds=0.2, max_retries=0,
                       retry_delay_seconds=0.0, timeouts={"other_tool": 1.0})
    msg, ok = await reg.execute({"id": "c", "name": "medium_tool", "args": {"q": "x"}})
    assert ok is False and json.loads(msg.content)["error"] == "timeout"


# ── ch08 T5:统一执行引擎——Schema 校验 / 权限门 / 重试分诊 / 审计 ──


async def test_schema_violation_returns_invalid_args_without_calling():
    attempts = {"n": 0}

    @tool
    async def strict(q: str) -> str:
        """严格。Args: q: 词"""
        attempts["n"] += 1
        return "x"

    spec = ToolSpec.make(strict)
    spec.parameters["properties"]["q"]["enum"] = ["a"]   # 加一个 enum 约束
    audits = []
    reg = ToolRegistry([strict], timeout_seconds=0.2, max_retries=2,
                       retry_delay_seconds=0.0, specs={"strict": spec},
                       audit=lambda **kw: audits.append(kw))
    msg, ok = await reg.execute({"id": "c", "name": "strict", "args": {"q": "b"}})
    assert ok is False and attempts["n"] == 0
    payload = json.loads(msg.content)
    assert payload["error"] == "invalid_args" and "enum" in payload["detail"]
    assert "q" in payload["detail"]                     # 字段路径必须出现在中文说明里
    assert audits[0]["status"] == "校验拦下" and audits[0]["retry_count"] == 0


async def test_write_requires_confirmation():
    calls = {"n": 0}

    @tool
    async def create_thing(v: str) -> str:
        """写。Args: v: 值"""
        calls["n"] += 1
        return json.dumps({"ok": True})

    spec = ToolSpec.make(create_thing, kind="write")
    reg = ToolRegistry([create_thing], timeout_seconds=0.2, specs={"create_thing": spec})
    msg, ok = await reg.execute({"id": "c", "name": "create_thing", "args": {"v": "1"}})
    assert ok is False and calls["n"] == 0
    assert json.loads(msg.content)["error"] == "permission_denied"
    msg2, ok2 = await reg.execute({"id": "c", "name": "create_thing", "args": {"v": "1"}},
                                  confirmed=True)
    assert ok2 is True and calls["n"] == 1


async def test_write_never_retries_on_timeout():
    calls = {"n": 0}

    @tool
    async def slow_write(v: str) -> str:
        """写且慢。Args: v: 值"""
        calls["n"] += 1
        await asyncio.sleep(5)
        return "x"

    spec = ToolSpec.make(slow_write, kind="write")
    reg = ToolRegistry([slow_write], timeout_seconds=0.1, max_retries=2,
                       retry_delay_seconds=0.0, specs={"slow_write": spec})
    msg, ok = await reg.execute({"id": "c", "name": "slow_write", "args": {"v": "1"}},
                                confirmed=True)
    assert ok is False and calls["n"] == 1
    assert json.loads(msg.content)["error"] == "timeout"


async def test_timeout_retries_and_reports_count():
    calls = {"n": 0}
    audits = []

    @tool
    async def slow(v: str) -> str:
        """慢。Args: v: 值"""
        calls["n"] += 1
        await asyncio.sleep(5)
        return "x"

    reg = ToolRegistry([slow], timeout_seconds=0.1, max_retries=2,
                       retry_delay_seconds=0.0, audit=lambda **kw: audits.append(kw))
    msg, ok = await reg.execute({"id": "c", "name": "slow", "args": {"v": "1"}},
                                conversation_id="7")
    assert ok is False and calls["n"] == 3
    assert audits[0]["status"] == "超时" and audits[0]["retry_count"] == 2
    assert audits[0]["conversation_id"] == "7" and audits[0]["duration_ms"] is not None


async def test_non_transient_error_not_retried():
    calls = {"n": 0}

    @tool
    async def boom(v: str) -> str:
        """炸。Args: v: 值"""
        calls["n"] += 1
        raise ValueError("业务错")

    reg = ToolRegistry([boom], timeout_seconds=0.2, max_retries=2, retry_delay_seconds=0.0)
    msg, ok = await reg.execute({"id": "c", "name": "boom", "args": {"v": "1"}})
    assert ok is False and calls["n"] == 1


# ── Review fix:anyio TaskGroup 把 MCP transport 故障包进 ExceptionGroup,必须递归看叶子 ──


def _raising_tool(exc: BaseException, calls: dict):
    @tool
    async def raising(v: str) -> str:
        """固定抛指定异常。Args: v: 值"""
        calls["n"] += 1
        raise exc

    return raising


async def test_exception_group_with_connection_error_retries_and_audits():
    """真实 MCP 调用失败形如 ExceptionGroup([httpx.ConnectError]) → 暂时性,重试到上限。"""
    calls = {"n": 0}
    audits = []
    raising = _raising_tool(ExceptionGroup("boom", [ConnectionError("x")]), calls)
    reg = ToolRegistry([raising], timeout_seconds=0.2, max_retries=2,
                       retry_delay_seconds=0.0, audit=lambda **kw: audits.append(kw))
    msg, ok = await reg.execute({"id": "c", "name": "raising", "args": {"v": "1"}})
    assert ok is False and calls["n"] == 3                    # 首次 + 2 重试
    assert json.loads(msg.content)["error"] == "tool_failed"
    assert len(audits) == 1
    assert audits[0]["status"] == "失败" and audits[0]["retry_count"] == 2


async def test_nested_exception_group_with_transport_error_retries():
    """两层嵌套(ExceptionGroup 套 ExceptionGroup)同样按叶子分诊。"""
    import httpx

    calls = {"n": 0}
    exc = ExceptionGroup("outer", [ExceptionGroup("inner", [httpx.ConnectError("x")])])
    raising = _raising_tool(exc, calls)
    reg = ToolRegistry([raising], timeout_seconds=0.2, max_retries=2, retry_delay_seconds=0.0)
    msg, ok = await reg.execute({"id": "c", "name": "raising", "args": {"v": "1"}})
    assert ok is False and calls["n"] == 3
    assert json.loads(msg.content)["error"] == "tool_failed"


async def test_exception_group_with_non_transient_leaf_not_retried():
    """组里有非暂时性叶子、且没有任何暂时性叶子 → 不重试。"""
    calls = {"n": 0}
    raising = _raising_tool(ExceptionGroup("boom", [ValueError("x")]), calls)
    reg = ToolRegistry([raising], timeout_seconds=0.2, max_retries=2, retry_delay_seconds=0.0)
    msg, ok = await reg.execute({"id": "c", "name": "raising", "args": {"v": "1"}})
    assert ok is False and calls["n"] == 1
    assert json.loads(msg.content)["error"] == "tool_failed"



async def test_business_empty_result_counts_as_success():
    @tool
    async def empty(v: str) -> str:
        """空。Args: v: 值"""
        return json.dumps({"error": "order_not_found", "order_id": v})

    reg = ToolRegistry([empty], timeout_seconds=0.2)
    msg, ok = await reg.execute({"id": "c", "name": "empty", "args": {"v": "9"}})
    assert ok is True and "order_not_found" in msg.content


async def test_audit_failure_does_not_block():
    @tool
    async def fine(v: str) -> str:
        """好。Args: v: 值"""
        return "y"

    async def broken_audit(**kw):
        raise RuntimeError("db down")

    reg = ToolRegistry([fine], timeout_seconds=0.2, audit=broken_audit)
    msg, ok = await reg.execute({"id": "c", "name": "fine", "args": {"v": "1"}})
    assert ok is True and msg.content == "y"


async def test_specs_absent_defaults_builtin_read_only():
    """Review Focus 5:裸工具(无 specs)按只读执行,旧行为不变。"""
    msg, ok = await _reg([ok_tool]).execute(CALL)   # 既有用例 helper
    assert ok is True


async def test_audit_fields_complete_on_success():
    """审计一条终态:成功也记,字段与 ToolAuditRepo.log 的关键字一一对上。"""
    audits = []

    @tool
    async def fine(v: str) -> str:
        """好。Args: v: 值"""
        return "y"

    spec = ToolSpec.make(fine, source="mcp", mcp_server="logistics")
    reg = ToolRegistry([fine], timeout_seconds=0.2,
                       specs={"fine": spec}, audit=lambda **kw: audits.append(kw))
    msg, ok = await reg.execute({"id": "c1", "name": "fine", "args": {"v": "1"}},
                                conversation_id="42")
    assert ok is True and len(audits) == 1
    a = audits[0]
    assert a["tool_call_id"] == "c1" and a["tool_name"] == "fine"
    assert a["tool_source"] == "mcp" and a["mcp_server"] == "logistics"
    assert a["arguments"] == {"v": "1"} and a["status"] == "成功"
    assert a["error_message"] is None and a["retry_count"] == 0
    assert isinstance(a["duration_ms"], int) and a["result_summary"] == "y"


async def test_validate_args_helper_names_field_and_constraint():
    """Task 7 复用面:合法入参空表,非法逐字段中文说明。"""
    from app.tools.registry import validate_args

    @tool
    async def helper(q: str) -> str:
        """校验。Args: q: 词"""
        return "x"

    spec = ToolSpec.make(helper)
    assert validate_args(spec, {"q": "ok"}) == []
    errors = validate_args(spec, {})
    assert errors and "q" in errors[0]


async def test_unknown_tool_audits_one_failure_row():
    """未知工具也是一次 execute:审计仍记一条终态(D6 只排除根本没轮到执行的调用)。"""
    audits = []
    reg = ToolRegistry([ok_tool], timeout_seconds=0.2, audit=lambda **kw: audits.append(kw))
    msg, ok = await reg.execute({"id": "c", "name": "nope", "args": {}})
    assert ok is False and json.loads(msg.content)["error"] == "unknown_tool"
    assert len(audits) == 1
    assert audits[0]["status"] == "失败" and audits[0]["tool_name"] == "nope"
    assert audits[0]["retry_count"] == 0


async def test_broken_schema_is_invalid_args_not_raise():
    """MCP 是外部 Schema 来源:坏引用不能让异常穿出 execute(永不抛出契约)。"""
    @tool
    async def weird(q: str) -> str:
        """怪。Args: q: 词"""
        return "x"

    spec = ToolSpec.make(weird)
    spec.parameters["properties"]["q"] = {"$ref": "#/$defs/Missing"}
    reg = ToolRegistry([weird], timeout_seconds=0.2, specs={"weird": spec})
    msg, ok = await reg.execute({"id": "c", "name": "weird", "args": {"q": "1"}})
    assert ok is False and json.loads(msg.content)["error"] == "invalid_args"


async def test_non_string_scalar_id_is_stringified():
    """provider 给 int id:归一成 str(与 ToolMessage 自身对 int/float 的强转同口径)。"""
    msg, ok = await _reg([ok_tool]).execute({"id": 7, "name": "ok_tool", "args": {"q": "hi"}})
    assert ok is True and msg.tool_call_id == "7"


async def test_dict_id_does_not_raise_and_audits_once():
    """非标量 id(dict)曾是漏网:ToolMessage 构造抛 ValidationError,且成功审计已先落一条,
    except ValidationError 再记第二条。契约:永不抛出 + 每次 execute 终态审计恰一条。"""
    audits = []
    reg = ToolRegistry([ok_tool], timeout_seconds=0.2, audit=lambda **kw: audits.append(kw))
    msg, ok = await reg.execute({"id": {"bad": 1}, "name": "ok_tool", "args": {"q": "hi"}})
    assert ok is True and msg.content == "结果-hi" and msg.tool_call_id == ""
    assert len(audits) == 1 and audits[0]["status"] == "成功"


async def test_non_string_name_does_not_raise():
    """非字符串工具名(dict/list 不可哈希)同样会抛穿 dict 查询:归一为 str 后按未知工具处理。"""
    msg, ok = await _reg([ok_tool]).execute({"id": "c", "name": {"bad": 1}, "args": {}})
    assert ok is False and json.loads(msg.content)["error"] == "unknown_tool"


# ── ch09 T11:trace 数据面透传——工具调用带上节点 config(LangChain 回调记 tool span) ──


class _RecordingTool:
    """假工具:只记录 ainvoke 收到的 kwargs,用于区分「带 config」与「原调用路径」。"""

    name = "recording_tool"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def ainvoke(self, args: dict, **kwargs):
        self.calls.append(kwargs)
        return "记录完成"


async def test_execute_forwards_config_to_tool():
    trace_config = {"configurable": {"thread_id": "88"}}
    fake = _RecordingTool()
    reg = ToolRegistry([fake], timeout_seconds=0.2)
    msg, ok = await reg.execute({"id": "c", "name": "recording_tool", "args": {"q": "x"}},
                                trace_config=trace_config)

    assert ok is True and msg.content == "记录完成"
    (kwargs,) = fake.calls
    assert kwargs["config"] is trace_config
    assert kwargs["config"]["configurable"]["thread_id"] == "88"


async def test_execute_without_trace_config_keeps_original_call():
    """trace_config=None(单测/未开观测):调用形态与旧实现逐字一致,不传 config kwarg。"""
    fake = _RecordingTool()
    reg = ToolRegistry([fake], timeout_seconds=0.2)
    msg, ok = await reg.execute({"id": "c", "name": "recording_tool", "args": {"q": "x"}})

    assert ok is True and msg.content == "记录完成"
    assert fake.calls == [{}]


async def test_message_build_failure_audits_once(monkeypatch):
    """成功路径先构造 ToolMessage 再审计:构造失败也不得留下「成功」+「校验拦下」两条。"""
    from langchain_core.messages import ToolMessage as _RealToolMessage

    from app.tools import registry as registry_module

    def _boom_first(*args, **kwargs):
        if kwargs.get("content") == "结果-hi":        # 只炸成功路径那一次构造
            _RealToolMessage(content="x", tool_call_id={"bad": 1})   # 原生 ValidationError
        return _RealToolMessage(*args, **kwargs)

    monkeypatch.setattr(registry_module, "ToolMessage", _boom_first)
    audits = []
    reg = ToolRegistry([ok_tool], timeout_seconds=0.2, audit=lambda **kw: audits.append(kw))
    msg, ok = await reg.execute({"id": "c", "name": "ok_tool", "args": {"q": "hi"}})
    assert ok is False and json.loads(msg.content)["error"] == "invalid_args"
    assert len(audits) == 1 and audits[0]["status"] == "校验拦下"
