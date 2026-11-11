# tests/test_app_assembly.py
"""装配面契约:注入 store 则全程不碰 DB(不建引擎、不探活、不构造落池通道/默认工具包),
但不建图不行——build_graph 组装零外呼,InMemory 形态也 compile(ch05 起图是唯一编排);
不注入则 DB 事实源 + lifespan 探活 fail-fast + make_toolkit_builder 装默认工具包。

lifespan 不经 httpx/ASGITransport 触发(它默认不跑 lifespan 事件),直接驱动
`app.router.lifespan_context(app)`(Starlette 存 lifespan 的入口,等价真实启动/收尾)。
"""
import logging
import socket

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy.exc import DBAPIError

import app.main
import app.tools
from app.core.config import Settings
from app.main import create_app
from app.services.context_store_mysql import MysqlContextStore
from app.services.session_store import InMemorySessionStore
from app.services.session_store_mysql import MysqlSessionStore
from app.services.summarizer import Summarizer
from tests.fakes import ScriptedChatModel


def _settings(**overrides) -> Settings:
    return Settings(
        _env_file=None,  # 封闭化:防真实 .env 串味
        llm_base_url="https://api.deepseek.com",
        llm_api_key="sk-test",
        llm_model="deepseek-chat",
        **overrides,
    )


def _chitchat_model() -> ScriptedChatModel:
    """闲聊意图 fake(两模型共用形态下意图一调即消费完,agent 全程零调用)。"""
    return ScriptedChatModel(scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')])


def _closed_port() -> int:
    """取一个当前空闲的端口(绑定后立刻释放):保证探活必然连不上,而非撞上真实服务。"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_injected_store_skips_db_entirely(monkeypatch):
    # 注入 store(单测形态):不建引擎、不构造落池通道/飞轮处理器与默认工具包,lifespan 不 ping;
    # 图照常 compile(组装零外呼)。用 boom 自证:装配路径若敢建引擎/构 sink,测试当场炸
    def boom(name: str):
        def _boom(*args, **kwargs):
            raise RuntimeError(f"注入 store 后装配不应调 {name}")

        return _boom

    monkeypatch.setattr("app.main.create_db_engine", boom("create_db_engine"))
    monkeypatch.setattr("app.main.make_low_conf_sink", boom("make_low_conf_sink"))
    monkeypatch.setattr("app.main.FlywheelProcessor", boom("FlywheelProcessor"))
    monkeypatch.setattr("app.main.make_toolkit_builder", boom("make_toolkit_builder"))
    monkeypatch.setattr("app.main.MCPToolSource", boom("MCPToolSource"))
    monkeypatch.setattr("app.main.AppPluginRuntime", boom("AppPluginRuntime"))
    store = InMemorySessionStore()
    app = create_app(_settings(), chat_model=_chitchat_model(), store=store)
    assert app.state.store is store  # 原样使用注入实例,不另包一层
    # ch08 Task 11:InMemory 形态不建插件运行时 / MCP 清单源(无 DB/Server 通道)
    assert app.state.plugin_runtime is None
    assert app.state.mcp_source is None
    async with app.router.lifespan_context(app):
        pass  # 不抛 = 未探活


class _FakeMCP:
    """MCP 清单源假件:记录 specs() 调用次数,返回固定 spec 列表(不连任何 Server)。"""

    def __init__(self, specs=None) -> None:
        self._specs = list(specs or [])
        self.calls = 0

    async def specs(self):
        self.calls += 1
        return list(self._specs)


def _mcp_tool_spec(name: str = "query_logistics"):
    """仿 MCP 清单里的物流工具 spec(裸 JSON Schema args_schema,同 test_tool_runtime)。"""
    from langchain_core.tools import StructuredTool

    from app.tools.catalog import ToolSpec

    async def _run(**kwargs) -> str:
        return "ok"

    tool = StructuredTool(name=name, description=f"{name} 由 MCP 提供",
                          args_schema={"type": "object", "properties": {}}, coroutine=_run)
    return ToolSpec.make(tool, source="mcp", mcp_server="logistics")


async def test_default_assembly_owns_db_and_builds_default_toolkit(monkeypatch):
    # 不注入 store(生产形态):DB 事实源 MysqlSessionStore,引擎由装配层建;
    # 默认工具包经 make_toolkit_builder 装配,生产三参(session_factory, settings, sink)原样透传
    seen: dict = {}

    def fake_make(session_factory, settings, sink, **kwargs):
        seen["session_factory"] = session_factory
        seen["settings"] = settings
        seen["sink"] = sink
        seen["kwargs"] = kwargs
        from app.graph.state import Toolkit

        async def _builder(cid, msg):
            return Toolkit([], None, None)

        return _builder

    monkeypatch.setattr("app.main.make_toolkit_builder", fake_make)
    settings = _settings()
    app = create_app(settings, chat_model=_chitchat_model())
    assert isinstance(app.state.store, MysqlSessionStore)
    assert seen["session_factory"] is not None
    assert seen["settings"] is settings  # 注入的 Settings 原样透传,不偷换 get_settings()
    assert seen["sink"] is not None  # 生产形态构造落池通道(检索闸+自评闸共用)
    # ch08 Task 11:生产形态的插件运行时与 MCP 清单源经关键字原样喂给 builder,
    # 且与 app.state 暴露的是同一实例(不建第二份运行时 / 清单源)
    assert seen["kwargs"]["plugin_runtime"] is app.state.plugin_runtime
    assert seen["kwargs"]["mcp_source"] is app.state.mcp_source
    assert app.state.plugin_runtime is not None
    assert app.state.mcp_source is not None


async def test_production_assembly_shares_one_runtime_and_exposes_mcp_source(monkeypatch):
    """ch08 Task 11 生产装配:AppPluginRuntime 只建一份(控制器裁定:不得在 builder
    闭包里再建第二份启动快照),原样喂给 make_toolkit_builder 并挂 app.state.plugin_runtime;
    不注入 mcp_source 时自建 MCPToolSource(settings),同一实例喂给 builder 并挂
    app.state.mcp_source——生产这才有物流/售后 MCP 工具。全程零外呼:引擎/客户端构造
    都不连 DB/Server。"""
    from app.tools.runtime import AppPluginRuntime

    built: list = []
    seen: dict = {}
    runtimes: list = []
    real_make = app.main.make_toolkit_builder
    real_runtime = app.main.AppPluginRuntime

    class FakeSource:
        def __init__(self, settings):
            self.settings = settings

        async def specs(self):
            return [_mcp_tool_spec()]

    def spy_runtime(settings, session_factory=None):
        instance = real_runtime(settings, session_factory)
        runtimes.append(instance)
        return instance

    def spy_make(session_factory, settings, sink, **kwargs):
        seen.update(kwargs)
        builder = real_make(session_factory, settings, sink, **kwargs)
        built.append(builder)
        return builder

    monkeypatch.setattr(app.main, "make_toolkit_builder", spy_make)
    monkeypatch.setattr(app.main, "MCPToolSource", FakeSource)
    monkeypatch.setattr(app.main, "AppPluginRuntime", spy_runtime)

    settings = _settings()
    application = create_app(settings)   # 引擎形态:不建连接,只构造引擎/工厂/客户端对象

    assert len(runtimes) == 1            # 控制器裁定:全装配只建一份运行时
    assert isinstance(application.state.plugin_runtime, AppPluginRuntime)
    assert application.state.plugin_runtime.settings is settings
    assert isinstance(application.state.mcp_source, FakeSource)
    assert application.state.mcp_source.settings is settings
    assert seen["plugin_runtime"] is application.state.plugin_runtime   # 同一实例,不建第二份快照
    assert seen["mcp_source"] is application.state.mcp_source

    # 行为级:MCP 清单经注入源进本轮 Toolkit(生产物流工具在席)
    toolkit = await built[-1]("7", "订单 1001 到哪了")
    assert [t.name for t in toolkit.business_tools] == [
        "query_order", "query_product", "echo", "create_ticket", "query_logistics"]
    assert toolkit.tool_specs["query_logistics"].mcp_server == "logistics"


async def test_injected_mcp_source_fake_is_wired_into_builder(monkeypatch):
    """注入 mcp_source(测试 fake)→ 不再自建 MCPToolSource;fake 原样进 builder
    (每轮构建恰调一次 specs()),且 app.state.mcp_source 即该 fake。"""
    seen: dict = {}
    fake = _FakeMCP([_mcp_tool_spec()])
    real_make = app.main.make_toolkit_builder

    def spy_make(session_factory, settings, sink, **kwargs):
        seen.update(kwargs)
        seen["builder"] = real_make(session_factory, settings, sink, **kwargs)
        return seen["builder"]

    def boom(*args, **kwargs):
        raise AssertionError("注入 mcp_source 后不应自建 MCPToolSource")

    monkeypatch.setattr(app.main, "make_toolkit_builder", spy_make)
    monkeypatch.setattr(app.main, "MCPToolSource", boom)

    application = create_app(_settings(), mcp_source=fake)
    assert application.state.mcp_source is fake
    assert seen["mcp_source"] is fake

    toolkit = await seen["builder"]("7", "x")
    assert fake.calls == 1                       # 每轮刷新恰一次清单
    assert toolkit.tool_specs["query_logistics"].source == "mcp"
    assert [t.name for t in toolkit.business_tools].count("query_logistics") == 1


async def test_make_toolkit_builder_binds_cid_user_message_and_tools(monkeypatch):
    """G4 位置参契约:GraphChatService 以 (conversation_id, 用户原话) 两个位置参调用
    toolkit_builder——原话必须落到 make_query_faq 的 user_message,业务工具为插件清单
    (query_order / query_product / echo / create_ticket),low_conf_sink 原样进 Toolkit(自评闸
    落池通道)。ch06:after_sales_retrieve 与 query_faq 同款绑定(kwargs 逐字一致),
    order_options 为 mock_data.list_orders() 的订单卡片候选。
    ch08:query_logistics 不再内置登记(函数本体保留),物流由 MCP Server 接管同名工具
    ——本用例是无 MCP 形态,故只剩内置项;MCP 清单与合并覆盖见 test_tool_mcp_client.py
    与 test_tool_runtime.py。"""
    seen: dict = {}

    def _fake_factory(kind):
        def _make(session_factory, settings, **kw):
            seen[kind] = kw
            return f"FAKE_{kind.upper()}"

        return _make

    monkeypatch.setattr(app.tools, "make_query_faq", _fake_factory("faq"))
    monkeypatch.setattr(app.tools, "make_after_sales_retrieve", _fake_factory("asr"))

    from app.tools import make_toolkit_builder

    builder = make_toolkit_builder(object(), _settings(), "SINK", mcp_source=None)
    toolkit = await builder("7", "能帮我代写论文吗")  # GraphChatService 的调用形态:两个位置参
    assert seen["faq"] == {"low_conf_sink": "SINK", "conversation_id": "7",
                           "user_message": "能帮我代写论文吗"}
    assert seen["asr"] == seen["faq"]  # 售后检索工具与 query_faq 同款绑定,不错位
    # 内置插件清单:query_logistics 已下线(物流由 MCP 接管,断言见 MCP 用例);
    # create_ticket 是本轮 build 的产物(session_factory 与 conversation_id 齐备)
    assert [t.name for t in toolkit.business_tools] == [
        "query_order", "query_product", "echo", "create_ticket"]
    assert set(toolkit.tool_specs) == {
        "query_order", "query_product", "echo", "create_ticket"}
    assert toolkit.low_conf_sink == "SINK"
    assert toolkit.query_faq == "FAKE_FAQ"
    assert toolkit.after_sales_retrieve == "FAKE_ASR"

    from app.tools import mock_data

    assert toolkit.order_options == mock_data.list_orders()  # 订单卡片候选注入
    assert toolkit.order_options  # 非空:3 张固定卡片(1001→1003)


async def test_build_graph_receives_ch06_model_params(monkeypatch):
    """ch06 预处理三模型透传:生产形态 resolve/expand 各建低温实例、intent_small 按
    settings 非空构造,三者原样进 build_graph;InMemory 形态(chat_model 已注入)
    三个参数全 None——单测不构造真实模型,不触网。"""
    real_build_graph = app.main.build_graph
    seen: list[dict] = []

    def spy_build_graph(**kwargs):
        seen.append(kwargs)
        return real_build_graph(**kwargs)

    monkeypatch.setattr(app.main, "build_graph", spy_build_graph)

    create_app(_settings(intent_small_model="qwen-turbo"))  # 生产形态
    prod = seen[-1]
    assert prod["resolve_llm"] is not None
    assert prod["expand_llm"] is not None
    assert prod["intent_small_llm"] is not None
    assert prod["resolve_llm"] is not prod["expand_llm"]  # 各自独立实例,互不共用

    create_app(_settings(intent_small_model="qwen-turbo"),
               chat_model=_chitchat_model(), store=InMemorySessionStore())
    inmem = seen[-1]
    assert (inmem["resolve_llm"], inmem["intent_small_llm"],
            inmem["expand_llm"]) == (None, None, None)


async def test_assembly_wires_tool_audit(monkeypatch):
    """ch08 Task 7 审计接线:生产形态 build_graph 收到的审计回调必须**可调用**
    (引擎以 self.audit(**kwargs) 调它,传裸 repo 实例会 TypeError 且被引擎 WARN 吞掉);
    用 repo 的 kwargs 调一次 → 恰一条 session.add + 一次 commit(行为级,isinstance 验不出)。
    InMemory 单测形态(注入 store)无 DB 通道 → audit 保持 None(不审计)。"""
    from unittest.mock import AsyncMock, MagicMock

    from app.db.models import ToolAuditLogORM

    session = MagicMock()
    session.commit = AsyncMock()
    factory = MagicMock()
    factory.return_value.__aenter__ = AsyncMock(return_value=session)
    factory.return_value.__aexit__ = AsyncMock(return_value=False)

    seen: list[dict] = []
    real_build_graph = app.main.build_graph

    def spy_build_graph(**kwargs):
        seen.append(kwargs)
        return real_build_graph(**kwargs)

    monkeypatch.setattr(app.main, "build_graph", spy_build_graph)
    create_app(_settings(), session_factory=factory)   # 引擎形态,审计走注入的假工厂
    audit = seen[-1]["audit"]
    assert callable(audit)
    await audit(conversation_id="7", tool_call_id="c1", tool_name="query_order",
                tool_source="builtin", mcp_server=None, arguments={"order_id": "1001"},
                result_summary='{"status": "已发货"}', status="成功", error_message=None,
                retry_count=0, duration_ms=3)
    row = session.add.call_args.args[0]
    assert isinstance(row, ToolAuditLogORM)
    assert row.tool_name == "query_order" and row.status == "成功"
    session.commit.assert_awaited_once()

    create_app(_settings(), chat_model=_chitchat_model(), store=InMemorySessionStore())
    assert seen[-1]["audit"] is None


def test_assembly_service_shares_audit_repo_instance(monkeypatch):
    """ch08 Task 8:生产形态 GraphChatService 的 audit_repo 与图共用同一 ToolAuditRepo
    实例(不新建第二个);InMemory 形态两者皆 None(无 DB 通道 → 不审计)。"""
    from app.tools.audit import ToolAuditRepo

    seen: list[dict] = []
    services: list = []
    real_build_graph = app.main.build_graph
    real_service = app.main.GraphChatService

    def spy_build_graph(**kwargs):
        seen.append(kwargs)
        return real_build_graph(**kwargs)

    def spy_service(*args, **kwargs):
        instance = real_service(*args, **kwargs)
        services.append(instance)
        return instance

    monkeypatch.setattr(app.main, "build_graph", spy_build_graph)
    monkeypatch.setattr(app.main, "GraphChatService", spy_service)

    create_app(_settings())                           # 生产形态(引擎分支,不触 DB 即建引擎对象)
    repo = services[-1].audit_repo
    assert isinstance(repo, ToolAuditRepo)
    assert seen[-1]["audit"] == repo.log              # 图拿的审计回调也绑在同一实例

    create_app(_settings(), chat_model=_chitchat_model(), store=InMemorySessionStore())
    assert services[-1].audit_repo is None             # 无 DB 通道 → 服务层不审计
    assert seen[-1]["audit"] is None


def test_assembly_wires_context_nodes(caplog, monkeypatch):
    """ch07 生产装配:引擎形态建 ctx_store(MysqlContextStore)+ 单例 Summarizer(逐轮
    共享,单飞守卫才按会话生效),两者经 app.state 暴露并原样进 build_graph;
    InMemory 形态(注入 store)两者 None,build_graph 吃缺省退化;并打启动自检
    [ctx:budget] 行。"""
    seen: list[dict] = []
    graphs: list = []
    built: list[Summarizer] = []
    real_build_graph = app.main.build_graph
    real_summarizer = app.main.Summarizer

    def spy_build_graph(**kwargs):
        seen.append(kwargs)
        graph = real_build_graph(**kwargs)
        graphs.append(graph)
        return graph

    def spy_summarizer(llm, store, settings):
        inst = real_summarizer(llm, store, settings)
        built.append(inst)
        return inst

    monkeypatch.setattr(app.main, "build_graph", spy_build_graph)
    monkeypatch.setattr(app.main, "Summarizer", spy_summarizer)
    with caplog.at_level(logging.INFO, logger="app.main"):
        prod = create_app(_settings())   # 引擎形态(不注入 store;不触 DB 即建引擎对象)
    assert isinstance(prod.state.ctx_store, MysqlContextStore)
    assert isinstance(prod.state.summarizer, Summarizer)
    assert len(built) == 1                                 # 单飞守卫按实例:全轮只一份
    assert prod.state.summarizer is built[0]
    assert "assemble_ctx" in graphs[-1].get_graph().nodes         # 拓扑首站在场
    assert seen[-1]["ctx_store"] is prod.state.ctx_store          # 原样透传,不另包
    assert seen[-1]["summarizer"] is prod.state.summarizer
    assert "[ctx:budget]" in caplog.text and "层1=" in caplog.text  # D7 启动自检 INFO

    inmem = create_app(_settings(), chat_model=_chitchat_model(), store=InMemorySessionStore())
    assert inmem.state.ctx_store is None and inmem.state.summarizer is None
    assert seen[-1]["ctx_store"] is None and seen[-1]["summarizer"] is None


def test_assembly_logs_budget_insufficiency(caplog):
    """D7/D17 启动自检:窗口压到 6000(滑窗为负)则 ERROR 报警文案逐字可见;
    [ctx:budget] INFO 行同场出现(校准信息)。"""
    with caplog.at_level(logging.INFO, logger="app.main"):
        create_app(_settings(model_context_window=6000), chat_model=_chitchat_model(),
                   store=InMemorySessionStore())
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("上下文预算不足" in r.getMessage() for r in errors)
    assert any("MODEL_CONTEXT_WINDOW" in r.getMessage() for r in errors)
    # 不注入 store 的生产形态同样打自检(设置解析后、装配早期)
    assert sum("[ctx:budget]" in r.getMessage() for r in caplog.records) >= 1


def test_assembly_logs_prompt_calibration(caplog):
    """D9 启动自检(终审 I4):打印三条人设 prompt 的实测 token vs system_reserve_tokens,
    实超预留的按路由 WARN——改 prompt/改口径必须连预算一起复核。"""
    from app.core.tokens import count_tokens
    from app.graph.prompts import (
        AGENT_AFTER_SALES_SYSTEM_PROMPT,
        AGENT_BUSINESS_SYSTEM_PROMPT,
        AGENT_KNOWLEDGE_SYSTEM_PROMPT,
    )

    measured = {"business": count_tokens(AGENT_BUSINESS_SYSTEM_PROMPT),
                "knowledge": count_tokens(AGENT_KNOWLEDGE_SYSTEM_PROMPT),
                "after_sales": count_tokens(AGENT_AFTER_SALES_SYSTEM_PROMPT)}

    # 默认预留 900:三条人设都装得下 → 只有 INFO 校准行,无 WARN
    with caplog.at_level(logging.INFO, logger="app.main"):
        create_app(_settings(), chat_model=_chitchat_model(), store=InMemorySessionStore())
    calib = [r for r in caplog.records if "[ctx:prompt_calib]" in r.getMessage()]
    assert len(calib) == 1
    line = calib[0].getMessage()
    assert all(f"{route}={n}" in line for route, n in measured.items())   # 实测值逐路在场
    assert "reserve=900" in line
    assert calib[0].levelno == logging.INFO
    assert not [r for r in caplog.records
                if r.levelno >= logging.WARNING and "[ctx:prompt_calib]" in r.getMessage()]

    # 预留压到 10:三条人设全超 → 每路一条 WARN(带路由名与实测/预留数字)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app.main"):
        create_app(_settings(system_reserve_tokens=10), chat_model=_chitchat_model(),
                   store=InMemorySessionStore())
    warns = [r.getMessage() for r in caplog.records
             if r.levelno == logging.WARNING and "[ctx:prompt_calib]" in r.getMessage()]
    assert len(warns) == 3
    for route in measured:
        assert any(route in msg and "reserve=10" in msg for msg in warns)


async def test_intent_small_llm_built_with_configured_small_model_name(monkeypatch):
    """F1:生产形态配了 intent_small_model 时,构造 intent_small_llm 的 get_chat_model
    调用必须带上该模型名——否则建出第二个大模型客户端,每轮白烧一次大模型调用。
    其余低温实例(resolve/expand/intent)的 model 参数应为 None(落回 settings.llm_model)。"""
    calls: list[dict] = []

    def spy_get_chat_model(settings, temperature=None, model=None):
        calls.append({"temperature": temperature, "model": model})
        return object()   # build_graph 组装期只透传模型对象,不调用其方法

    monkeypatch.setattr(app.main, "get_chat_model", spy_get_chat_model)

    create_app(_settings(intent_small_model="small-x"))   # 生产形态,不注入 chat_model

    models = [c["model"] for c in calls]
    assert "small-x" in models                       # 有小模型名的构造真实存在
    assert models.count("small-x") == 1              # 且只有 intent_small_llm 用它
    # 其余调用没传 model(None = settings.llm_model),不是把大模型名塞给小模型
    assert all(c["model"] is None for c in calls if c["model"] != "small-x")
    # 三个 role 的低温实例都构造了(消解/小模型/扩写)
    assert sum(1 for c in calls if c["temperature"] == 0) >= 3


async def test_assembly_wires_flywheel_and_sink_on_new(monkeypatch):
    """ch09 T7 生产装配:先建一份 FlywheelProcessor(模型低温、flywheel_model 生效),
    再建 sink 并把 on_new 绑到该实例的 on_new;两者与 app.state.flywheel 同源。
    InMemory 单测形态 flywheel/sink 皆 None(不建处理器,既有行为不变)。"""
    seen: dict = {}
    processors: list = []
    registry_kwargs: list[dict] = []
    real_processor = app.main.FlywheelProcessor
    real_make = app.main.make_low_conf_sink
    real_registry = app.main.build_default_registry

    def spy_processor(session_factory, llm, settings):
        instance = real_processor(session_factory, llm, settings)
        processors.append(instance)
        return instance

    def spy_make(session_factory, **kwargs):
        seen["on_new"] = kwargs.get("on_new")
        return real_make(session_factory, **kwargs)

    def spy_registry(session_factory, settings, **kwargs):
        registry_kwargs.append(kwargs)
        return real_registry(session_factory, settings, **kwargs)

    def fake_get_chat_model(settings, temperature=None, model=None):
        seen.setdefault("models", []).append({"temperature": temperature, "model": model})
        return object()   # 处理器只是持有模型对象,装配期不调用

    monkeypatch.setattr(app.main, "FlywheelProcessor", spy_processor)
    monkeypatch.setattr(app.main, "make_low_conf_sink", spy_make)
    monkeypatch.setattr(app.main, "build_default_registry", spy_registry)
    monkeypatch.setattr(app.main, "get_chat_model", fake_get_chat_model)

    prod = create_app(_settings(flywheel_model="fly-model"))
    assert len(processors) == 1                                # 全装配只建一份处理器
    assert isinstance(prod.state.flywheel, real_processor)
    assert prod.state.flywheel is processors[0]                # 挂 state 的就是喂给 sink 的那份
    assert seen["on_new"] == prod.state.flywheel.on_new        # 落池即触发绑同一实例
    assert {"temperature": 0, "model": "fly-model"} in seen["models"]  # 飞轮低温 + 自定模型
    assert registry_kwargs[-1]["flywheel"] is prod.state.flywheel  # 作业复用同一单例(spec D12)

    processors.clear()
    inmem = create_app(_settings(), chat_model=_chitchat_model(), store=InMemorySessionStore())
    assert inmem.state.flywheel is None                        # InMemory 不建处理器
    assert processors == []                                    # 未构造过任何实例


async def test_lifespan_ping_fails_fast_when_db_unreachable():
    # fail-fast:启动探活连不上 → 拒启(而非让第一个请求吃 503)
    app = create_app(_settings(db_port=_closed_port()))
    with pytest.raises(DBAPIError):
        async with app.router.lifespan_context(app):
            pass


@pytest.mark.integration
async def test_lifespan_ping_ok_when_db_up():
    # 生产形态真启动:docker compose up -d 后探活通过
    import asyncio

    async def mysql_up() -> bool:
        try:
            await asyncio.to_thread(socket.create_connection, ("127.0.0.1", 3307), 0.5)
            return True
        except OSError:
            return False

    if not await mysql_up():
        pytest.skip("MySQL(127.0.0.1:3307)未启动:先 docker compose up -d")

    from app.core.config import get_settings

    app = create_app(get_settings())
    async with app.router.lifespan_context(app):
        assert isinstance(app.state.store, MysqlSessionStore)
