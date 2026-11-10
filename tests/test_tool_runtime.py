# tests/test_tool_runtime.py
"""AppPluginRuntime 两段构建(D15)+ async toolkit builder 装配单测。

钉死三条契约:①startup_catalog 幂等(插件只 build 一次、ctx 不绑会话),round_catalog
每轮以 (settings, session_factory, conversation_id) 重 build,同轮结果只进当轮目录、
不回流启动快照;②空结果 / build 抛异常一概保留启动快照项(ruling:插件坏一轮不清表);
③make_toolkit_builder 现为协程:内置插件清单在前、MCP 清单在后,重名 MCP 覆盖内置,
Toolkit.tool_specs 与 business_tools 同源。插件发现全 monkeypatch,不依赖真实插件目录。
"""
import logging

from langchain_core.tools import StructuredTool, tool

import app.tools
from app.core.config import Settings
from app.tools.catalog import PluginContext, ToolSpec
from app.tools.runtime import AppPluginRuntime


def _settings(**over) -> Settings:
    kw = {
        "_env_file": None,  # 屏蔽 .env:单测封闭(先例:tests/test_tool_catalog.py)
        "llm_base_url": "https://api.test/v1",
        "llm_api_key": "sk-test",
        "llm_model": "test-model",
    }
    kw.update(over)
    return Settings(**kw)


@tool
def snapshot_tool(q: str) -> str:
    """启动快照工具。Args: q: 关键词"""
    return "snapshot"


@tool
def round_tool(q: str) -> str:
    """每轮覆盖工具。Args: q: 关键词"""
    return "round"


def _mcp_tool(name: str) -> StructuredTool:
    """仿 adapters 转出的形状:args_schema 是裸 JSON Schema dict,不是 pydantic 模型。"""
    async def _run(**kwargs) -> str:
        return "ok"

    return StructuredTool(name=name, description=f"{name} 由 MCP 提供",
                          args_schema={"type": "object", "properties": {}},
                          coroutine=_run)


class _FakeMCP:
    def __init__(self, specs: list[ToolSpec]) -> None:
        self._specs = list(specs)
        self.calls = 0

    async def specs(self) -> list[ToolSpec]:
        self.calls += 1
        return list(self._specs)


# ── AppPluginRuntime:启动快照 + 每轮覆盖 ─────────────────────────────────────


async def test_startup_catalog_is_idempotent_and_round_rebuilds_with_conversation(monkeypatch):
    seen: list[PluginContext] = []

    def build(ctx: PluginContext) -> list[ToolSpec]:
        seen.append(ctx)
        return [ToolSpec.make(snapshot_tool)]

    monkeypatch.setattr("app.tools.runtime.discover_plugins", lambda: [build])
    sf = object()
    runtime = AppPluginRuntime(_settings(), session_factory=sf)

    startup = runtime.startup_catalog()
    assert runtime.startup_catalog() is startup          # 幂等:不重复 build
    assert len(seen) == 1
    assert seen[0].conversation_id is None               # 启动快照不绑会话
    assert seen[0].session_factory is None               # 也不带 DB 通道
    assert startup.names() == ["snapshot_tool"]

    per_round = runtime.round_catalog("42")
    assert seen[-1].conversation_id == "42"              # 数字串原样透传,不转 int
    assert isinstance(seen[-1].conversation_id, str)
    assert seen[-1].session_factory is sf
    assert seen[-1].settings is runtime.settings
    assert per_round.names() == ["snapshot_tool"]        # 静态插件每轮重建等价项


async def test_round_catalog_keeps_tool_when_rebuild_returns_empty(monkeypatch):
    def build(ctx: PluginContext) -> list[ToolSpec]:
        return [] if ctx.conversation_id is not None else [ToolSpec.make(snapshot_tool)]

    monkeypatch.setattr("app.tools.runtime.discover_plugins", lambda: [build])
    runtime = AppPluginRuntime(_settings(), session_factory=object())
    startup = runtime.startup_catalog()
    assert runtime.round_catalog("42").names() == startup.names() == ["snapshot_tool"]


async def test_round_catalog_keeps_entry_when_build_raises(caplog, monkeypatch):
    """插件本轮 build 抛错(如 cid 非数字)→ WARN + 保留启动快照项,不清表、不上抛。"""
    def build(ctx: PluginContext) -> list[ToolSpec]:
        if ctx.conversation_id is None:
            return [ToolSpec.make(snapshot_tool)]
        raise ValueError("invalid literal for int() with base 10: 'abc'")

    monkeypatch.setattr("app.tools.runtime.discover_plugins", lambda: [build])
    runtime = AppPluginRuntime(_settings(), session_factory=object())
    runtime.startup_catalog()
    with caplog.at_level(logging.WARNING, logger="app.tools.runtime"):
        per_round = runtime.round_catalog("abc")
    assert per_round.names() == ["snapshot_tool"]
    warns = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("沿用启动快照" in m and "ValueError" in m for m in warns)


async def test_round_catalog_adds_round_tools_without_mutating_snapshot(monkeypatch):
    def build(ctx: PluginContext) -> list[ToolSpec]:
        return [ToolSpec.make(round_tool)] if ctx.conversation_id else [ToolSpec.make(snapshot_tool)]

    monkeypatch.setattr("app.tools.runtime.discover_plugins", lambda: [build])
    runtime = AppPluginRuntime(_settings(), session_factory=object())
    startup = runtime.startup_catalog()
    per_round = runtime.round_catalog("42")
    assert per_round.names() == ["snapshot_tool", "round_tool"]
    assert startup.names() == ["snapshot_tool"]          # 每轮覆盖不回流启动快照


# ── make_toolkit_builder:内置 + MCP 合并,产出 tool_specs ────────────────────


async def test_toolkit_builder_merges_builtin_then_mcp():
    mcp_spec = ToolSpec.make(_mcp_tool("query_logistics"), source="mcp", mcp_server="logistics")
    source = _FakeMCP([mcp_spec])
    builder = app.tools.make_toolkit_builder(object(), _settings(), None, mcp_source=source)

    toolkit = await builder("7", "订单 1001 到哪了")

    assert [t.name for t in toolkit.business_tools] == [
        "query_order", "query_product", "echo", "create_ticket", "query_logistics"]
    assert set(toolkit.tool_specs) == {
        "query_order", "query_product", "echo", "create_ticket", "query_logistics"}
    assert toolkit.tool_specs["query_logistics"].source == "mcp"
    assert toolkit.tool_specs["query_logistics"].mcp_server == "logistics"
    assert toolkit.tool_specs["query_order"].source == "builtin"
    assert source.calls == 1                              # 每轮刷新恰一次清单
    assert toolkit.query_faq is not None and toolkit.after_sales_retrieve is not None
    assert toolkit.order_options == app.tools.mock_data.list_orders()


async def test_toolkit_builder_mcp_overrides_same_name_builtin(caplog):
    """重名 MCP 覆盖内置:清单里只剩 MCP 那份,且 WARN(物流接管的机制保障)。"""
    mcp_order = ToolSpec.make(_mcp_tool("query_order"), source="mcp", mcp_server="after_sales")
    builder = app.tools.make_toolkit_builder(object(), _settings(), None,
                                             mcp_source=_FakeMCP([mcp_order]))
    with caplog.at_level(logging.WARNING, logger="app.tools.catalog"):
        toolkit = await builder("7", "x")

    assert [t.name for t in toolkit.business_tools].count("query_order") == 1
    assert toolkit.tool_specs["query_order"].source == "mcp"
    assert toolkit.tool_specs["query_order"].mcp_server == "after_sales"
    assert any("覆盖内置" in r.getMessage() for r in caplog.records
               if r.levelno == logging.WARNING)


async def test_toolkit_builder_without_mcp_source_has_builtin_specs_only():
    """无 MCP 形态(单测/未接线):只剩内置插件清单,tool_specs 全 builtin。"""
    builder = app.tools.make_toolkit_builder(object(), _settings(), "SINK")
    toolkit = await builder("7", "x")

    assert [t.name for t in toolkit.business_tools] == [
        "query_order", "query_product", "echo", "create_ticket"]
    assert all(spec.source == "builtin" for spec in toolkit.tool_specs.values())
    assert toolkit.low_conf_sink == "SINK"
