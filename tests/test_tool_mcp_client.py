# tests/test_tool_mcp_client.py
"""MCPToolSource 清单源单测:两 Server 并行取清单、逐 spec 标来源,故障按 Server 粒度
回退上次成功快照(spec §5.4 / Review Focus 3),从不抛异常。

全部 fake 客户端,不连真实 MCP Server:
- 一个 get_tools(server_name=...) 按 Server 名回不同工具集的假客户端,钉「合并与来源标注」;
- 抛错/挂起的假客户端,钉「失败或超时 → 该 Server 上次成功快照顶替;从无成功 → 空清单」;
- 一处 monkeypatch 模块级 MultiServerMCPClient 构造,钉 D11 的 handle_tool_errors=False
  (0.3.2 里它是构造参数,不是 get_tools 关键字)。
"""
import asyncio
import logging

from langchain_core.tools import StructuredTool

from app.core.config import Settings
from app.tools import mcp_client as mcp_module
from app.tools.mcp_client import MCPToolSource


def _settings(**over) -> Settings:
    kw = {
        "_env_file": None,  # 屏蔽 .env:单测封闭(先例:tests/test_tool_catalog.py)
        "llm_base_url": "https://api.test/v1",
        "llm_api_key": "sk-test",
        "llm_model": "test-model",
    }
    kw.update(over)
    return Settings(**kw)


def _mcp_tool(name: str) -> StructuredTool:
    """仿 adapters 转出的形状:args_schema 是裸 JSON Schema dict(不是 pydantic 模型)。"""
    async def _run(**kwargs) -> str:
        return "ok"

    return StructuredTool(name=name, description=f"{name} 由 MCP 提供",
                          args_schema={"type": "object", "properties": {}},
                          coroutine=_run)


class _FakeClient:
    """按 Server 名回工具/抛错/挂起的假 MultiServerMCPClient(只实现 get_tools)。"""

    def __init__(self, tools_by_server: dict, *, fail=(), hang=()) -> None:
        self._tools = tools_by_server
        self._fail = set(fail)
        self._hang = set(hang)
        self.calls: list[str] = []

    async def get_tools(self, *, server_name: str):
        self.calls.append(server_name)
        if server_name in self._hang:
            await asyncio.sleep(10)      # 外层 wait_for 会取消
        if server_name in self._fail:
            raise ConnectionError(f"{server_name} 连不上")
        return list(self._tools.get(server_name, []))


async def test_specs_marks_server_and_merges():
    client = _FakeClient({"logistics": [_mcp_tool("query_logistics")],
                          "after_sales": [_mcp_tool("refund_progress")]})
    source = MCPToolSource(_settings(), client=client)

    specs = await source.specs()

    assert [s.name for s in specs] == ["query_logistics", "refund_progress"]   # 固定序
    assert [(s.source, s.mcp_server) for s in specs] == [
        ("mcp", "logistics"), ("mcp", "after_sales")]
    assert all(s.parameters["type"] == "object" for s in specs)   # dict args_schema 原样转 JSON Schema
    assert sorted(client.calls) == ["after_sales", "logistics"]


async def test_server_down_keeps_its_snapshot(caplog):
    client = _FakeClient({"logistics": [_mcp_tool("query_logistics")],
                          "after_sales": [_mcp_tool("refund_progress")]})
    source = MCPToolSource(_settings(), client=client)
    assert len(await source.specs()) == 2                     # 首轮两 Server 都成功

    client._tools["after_sales"] = [_mcp_tool("refund_progress_v2")]
    client._fail = {"logistics"}
    with caplog.at_level(logging.WARNING, logger="app.tools.mcp_client"):
        specs = await source.specs()

    assert [s.name for s in specs] == ["query_logistics", "refund_progress_v2"]  # 各自最新
    warns = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("logistics" in m and "快照" in m for m in warns)


async def test_server_never_up_returns_empty_no_raise(caplog):
    source = MCPToolSource(_settings(), client=_FakeClient({}, fail={"logistics", "after_sales"}))
    with caplog.at_level(logging.WARNING, logger="app.tools.mcp_client"):
        assert await source.specs() == []                     # 不抛,空清单
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 2


async def test_refresh_timeout_falls_back_to_snapshot(caplog):
    client = _FakeClient({"logistics": [_mcp_tool("query_logistics")],
                          "after_sales": [_mcp_tool("refund_progress")]})
    source = MCPToolSource(_settings(mcp_tool_list_timeout_seconds=0.05), client=client)
    assert len(await source.specs()) == 2

    client._hang = {"logistics", "after_sales"}
    with caplog.at_level(logging.WARNING, logger="app.tools.mcp_client"):
        specs = await source.specs()

    assert [s.name for s in specs] == ["query_logistics", "refund_progress"]
    assert any("超时" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


async def test_client_built_with_two_streamable_http_servers_and_tool_errors_off(monkeypatch):
    """D11:构造期即 handle_tool_errors=False——adapter 默认 True 会把 MCP isError 结果
    变成正常返回内容,MCP 故障必须归真故障。"""
    seen: dict = {}

    def fake_client(connections, **kwargs):
        seen["connections"] = connections
        seen["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(mcp_module, "MultiServerMCPClient", fake_client)
    settings = _settings(mcp_logistics_url="http://mcp-a/mcp",
                         mcp_after_sales_url="http://mcp-b/mcp")

    MCPToolSource(settings)

    assert seen["connections"] == {
        "logistics": {"transport": "streamable_http", "url": "http://mcp-a/mcp"},
        "after_sales": {"transport": "streamable_http", "url": "http://mcp-b/mcp"},
    }
    assert seen["kwargs"].get("handle_tool_errors") is False


def _mcp_block_tool(name: str) -> StructuredTool:
    """仿 adapters 0.3.2 的真实返回:content_and_artifact 工具,content 是带 lc_ id 的文本块。"""
    from langchain_core.messages.content import create_text_block

    async def _run(**kwargs):
        return [create_text_block(text='{"order_id": "1001", "carrier": "顺丰速运"}')], None

    return StructuredTool(name=name, description=f"{name} 由 MCP 提供",
                          args_schema={"type": "object",
                                       "properties": {"order_id": {"type": "string"}},
                                       "required": ["order_id"]},
                          coroutine=_run, response_format="content_and_artifact")


async def test_mcp_tool_result_unwrapped_to_plain_text():
    """MCP 文本结果必须原样成 str:不吃掉块包装(id 每次随机 lc_ UUID)再被引擎二次 json.dumps。"""
    source = MCPToolSource(_settings(),
                           client=_FakeClient({"logistics": [_mcp_block_tool("query_logistics")]}))
    spec = (await source.specs())[0]

    out = await spec.tool.ainvoke({"order_id": "1001"})

    assert out == '{"order_id": "1001", "carrier": "顺丰速运"}'   # 纯文本,无块包装
    assert "lc_" not in out and '"type"' not in out
    assert spec.tool.name == "query_logistics"                    # bind_tools 面不变
    assert spec.tool.args_schema == {"type": "object",
                                     "properties": {"order_id": {"type": "string"}},
                                     "required": ["order_id"]}


async def test_mcp_tool_result_through_registry_is_inner_json():
    """引擎侧:ToolMessage.content 就是内层 JSON 文本,不含转义/随机 id;审计结果确定。"""
    from app.tools.catalog import ToolSpec
    from app.tools.registry import ToolRegistry

    source = MCPToolSource(_settings(),
                           client=_FakeClient({"logistics": [_mcp_block_tool("query_logistics")]}))
    spec = (await source.specs())[0]
    audited = []

    async def audit(**kw):
        audited.append(kw)

    reg = ToolRegistry([spec.tool], specs={spec.name: spec}, audit=audit,
                       timeout_seconds=1, max_retries=0, retry_delay_seconds=0)
    msg, ok = await reg.execute({"id": "c1", "name": "query_logistics",
                                 "args": {"order_id": "1001"}})

    assert ok is True
    assert msg.content == '{"order_id": "1001", "carrier": "顺丰速运"}'
    assert audited[0]["result_summary"] == msg.content   # 审计结果与模型所见一致且可复现


async def test_mcp_tool_non_text_block_falls_back_to_json():
    """非文本块(图片/文件)无「内层 JSON」可拆:整表 json.dumps,不丢内容。"""
    async def _run(**kwargs):
        return [{"type": "image", "base64": "AAA", "mime_type": "image/png"}], None

    tool = StructuredTool(name="shot", description="d",
                          args_schema={"type": "object", "properties": {}},
                          coroutine=_run, response_format="content_and_artifact")
    source = MCPToolSource(_settings(), client=_FakeClient({"logistics": [tool]}))
    spec = (await source.specs())[0]

    out = await spec.tool.ainvoke({})
    assert isinstance(out, str)
    import json as _json
    assert _json.loads(out) == [{"type": "image", "base64": "AAA", "mime_type": "image/png"}]
