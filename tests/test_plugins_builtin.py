# tests/test_plugins_builtin.py
"""内置插件单测:业务插件只登记订单/商品两件只读工具(物流由 MCP 接管,不登记);
工单插件是唯一写工具,无 DB 上下文时返回空清单(启动快照形态),上下文齐备时每轮
build 把字符串 conversation_id 归一成 int 绑定到当轮工具本体;echo_demo 演示
「新增一个文件即被 discover_plugins 收录」(验收 1)。
"""
import json

import pytest

from app.core.config import Settings
from app.tools import ecommerce
from app.tools.catalog import PluginContext, discover_plugins
from app.tools.plugins import business, echo_demo, ticketing


def _settings():
    return Settings(_env_file=None, llm_base_url="https://api.test/v1",
                    llm_api_key="sk-test", llm_model="test-model")


def test_business_registers_order_and_product_only():
    specs = business.build(PluginContext(_settings()))
    assert [s.name for s in specs] == ["query_order", "query_product"]
    assert all(s.kind == "read" and s.source == "builtin" for s in specs)


def test_business_reuses_ecommerce_originals():
    """插件只登记原件,不包一层副本:模块级 @tool 无状态,跨轮复用安全。"""
    specs = business.build(PluginContext(_settings()))
    assert [s.tool for s in specs] == [ecommerce.query_order, ecommerce.query_product]


@pytest.mark.parametrize("ctx_extra", [
    {"session_factory": object()},          # 缺 conversation_id
    {"conversation_id": "7"},               # 缺 session_factory
])
async def test_ticketing_absent_when_either_context_part_missing(ctx_extra):
    assert ticketing.build(PluginContext(_settings(), **ctx_extra)) == []


async def test_ticketing_absent_without_context_present_with_it():
    assert ticketing.build(PluginContext(_settings())) == []
    spec = ticketing.build(PluginContext(_settings(), session_factory=object(),
                                         conversation_id="7"))[0]
    assert spec.kind == "write" and spec.name == "create_ticket"
    assert "工单" in spec.description
    assert set(spec.parameters["properties"]) == {"description", "ticket_type"}
    assert spec.parameters["required"] == ["description", "ticket_type"]


def test_echo_demo_discovered_and_cataloged():
    """验收 1:echo_demo 只加一个文件即被 discover_plugins 收录,echo 进目录。"""
    builds = discover_plugins()
    assert echo_demo.build in builds
    specs = [spec for build in builds for spec in build(PluginContext(_settings()))]
    echo_spec = next(spec for spec in specs if spec.name == "echo")
    assert echo_spec.kind == "read" and echo_spec.source == "builtin"
    assert echo_spec.parameters["required"] == ["text"]


async def test_ticketing_binds_conversation_at_build_time(monkeypatch):
    seen = {}
    def fake_make(session_factory, conversation_id):
        seen["cid"] = conversation_id
        from langchain_core.tools import tool
        @tool
        async def create_ticket(description: str, ticket_type: str) -> str:
            """建单。Args: description: 描述 ticket_type: 类型"""
            return json.dumps({"ticket_no": "T1"})
        return create_ticket
    monkeypatch.setattr("app.tools.plugins.ticketing.make_create_ticket", fake_make)
    ticketing.build(PluginContext(_settings(), session_factory=object(), conversation_id="7"))
    assert seen["cid"] == 7   # 每轮 build 绑定本轮会话,字符串经 int() 归一
