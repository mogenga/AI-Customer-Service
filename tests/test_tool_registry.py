# tests/test_tool_registry.py
"""ToolRegistry:校验/超时/重试/未知工具;核心不变式——execute 永不抛出,总产 ToolMessage。"""
import asyncio
import json

from langchain_core.tools import tool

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
        raise RuntimeError("抖动")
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
        raise RuntimeError("boom")

    msg, ok = await _reg([always], max_retries=2).execute({"id": "c", "name": "always", "args": {"q": "x"}})
    assert ok is False and attempts["n"] == 3          # 首次 + 2 重试
    assert json.loads(msg.content)["error"] == "tool_failed"


async def test_timeout_treated_as_failure():
    msg, ok = await _reg([slow_tool], max_retries=1).execute({"id": "c", "name": "slow_tool", "args": {"q": "x"}})
    assert ok is False and json.loads(msg.content)["error"] == "tool_failed"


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
    # timeouts 里只有别的工具的名字 → 回退默认 timeout_seconds:0.3s 工具被 0.2s 兜成 tool_failed
    reg = ToolRegistry([medium_tool], timeout_seconds=0.2, max_retries=0,
                       retry_delay_seconds=0.0, timeouts={"other_tool": 1.0})
    msg, ok = await reg.execute({"id": "c", "name": "medium_tool", "args": {"q": "x"}})
    assert ok is False and json.loads(msg.content)["error"] == "tool_failed"
