# tests/test_tool_catalog.py
"""ToolSpec / ToolCatalog / 插件发现单测。

钉死三条契约:①ToolSpec 构造期三样齐备(名/描述/JSON Schema)缺一即 ValueError;
②ToolCatalog 登记序稳定、同名后者覆盖,MCP 覆盖内置与同源重名都 WARN;
③discover_plugins 只收有 build 的模块,单模块导入失败 ERROR 跳过、不炸启动。
插件扫描用 monkeypatch 换掉 pkgutil/importlib,不依赖真实插件目录内容。
"""
import logging
import pkgutil

import pytest
from langchain_core.tools import tool

from app.core.config import Settings
from app.tools.catalog import PluginContext, ToolCatalog, ToolSpec, discover_plugins


def _settings():
    return Settings(_env_file=None, llm_base_url="https://api.test/v1",
                    llm_api_key="sk-test", llm_model="test-model")


@tool
def read_thing(q: str) -> str:
    """读一个东西。Args: q: 关键词"""
    return "ok"


def test_plugin_context_holds_settings_and_optional_round_fields():
    ctx = PluginContext(_settings())
    assert (ctx.session_factory, ctx.conversation_id) == (None, None)
    assert ctx.settings.mcp_call_timeout_seconds == 10.0   # Task 1 的 Settings 直接被插件消费


def test_spec_requires_three_parts():
    spec = ToolSpec.make(read_thing)
    assert spec.name == "read_thing" and spec.description.startswith("读一个东西")
    assert spec.parameters["properties"]["q"]["type"] == "string"
    assert (spec.kind, spec.source, spec.mcp_server) == ("read", "builtin", None)


def test_spec_rejects_tool_without_args_schema():
    class NoSchema:
        name, description, args_schema = "x", "d", None
    with pytest.raises(ValueError):
        ToolSpec.make(NoSchema())


def test_spec_rejects_empty_description_at_construction():
    with pytest.raises(ValueError):
        ToolSpec(name="x", description="", parameters={"type": "object"},
                 kind="read", source="builtin", mcp_server=None, tool=read_thing)


def test_catalog_mcp_overrides_builtin():
    builtin = ToolSpec.make(read_thing, source="builtin")
    mcp = ToolSpec.make(read_thing, source="mcp", mcp_server="logistics")
    catalog = ToolCatalog([builtin])
    catalog.register(mcp)
    assert catalog.get("read_thing").source == "mcp"
    assert catalog.names() == ["read_thing"]


def test_catalog_warns_on_mcp_override_and_same_source_duplicate(caplog):
    builtin = ToolSpec.make(read_thing, source="builtin")
    mcp = ToolSpec.make(read_thing, source="mcp", mcp_server="logistics")
    with caplog.at_level(logging.WARNING, logger="app.tools.catalog"):
        catalog = ToolCatalog([builtin, builtin])   # 同源重名
        catalog.register(mcp)                       # MCP 覆盖内置
    assert catalog.names() == ["read_thing"] and len(catalog.list()) == 1
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("同名工具重复登记" in m for m in warnings)        # 同源重名 WARN
    assert any("MCP" in m and "覆盖内置" in m for m in warnings)  # MCP 覆盖内置 WARN


def test_catalog_keeps_mcp_when_builtin_registers_after_it(caplog):
    """登记序反过来也不能让内置顶掉同名 MCP(D2「MCP 覆盖内置」与顺序无关)。"""
    builtin = ToolSpec.make(read_thing, source="builtin")
    mcp = ToolSpec.make(read_thing, source="mcp", mcp_server="logistics")
    catalog = ToolCatalog([mcp])
    with caplog.at_level(logging.WARNING, logger="app.tools.catalog"):
        catalog.register(builtin)
    assert catalog.get("read_thing").source == "mcp"
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_discover_plugins_finds_build_and_skips_broken(monkeypatch, caplog):
    # ModuleInfo 为 3 元组(module_finder, name, ispkg);brief 的 2 元组伪造件与真实返回形不符
    monkeypatch.setattr("app.tools.catalog.pkgutil.iter_modules",
                        lambda pkg: [pkgutil.ModuleInfo(None, "a", False),
                                     pkgutil.ModuleInfo(None, "b", False),
                                     pkgutil.ModuleInfo(None, "c", False)])
    monkeypatch.setattr("app.tools.catalog.importlib.import_module",
                        lambda name: (_ for _ in ()).throw(RuntimeError("boom"))
                        if name.endswith("b") else type("M", (), {"build": lambda ctx: []}))
    with caplog.at_level(logging.ERROR, logger="app.tools.catalog"):
        assert len(discover_plugins()) == 2   # a、c 有 build;b 导入失败被跳过
    assert any(r.levelno == logging.ERROR and "boom" in r.getMessage() for r in caplog.records)


def test_discover_plugins_skips_module_without_build(monkeypatch):
    monkeypatch.setattr("app.tools.catalog.pkgutil.iter_modules",
                        lambda pkg: [pkgutil.ModuleInfo(None, "plain", False)])
    monkeypatch.setattr("app.tools.catalog.importlib.import_module",
                        lambda name: type("M", (), {"something_else": 1}))
    assert discover_plugins() == []
