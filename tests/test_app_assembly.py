# tests/test_app_assembly.py
"""装配面契约(T12):注入 store 则全程不碰 DB;不注入则 DB 事实源 + lifespan 探活 fail-fast。

lifespan 不经 httpx/ASGITransport 触发(它默认不跑 lifespan 事件),直接驱动
`app.router.lifespan_context(app)`(Starlette 存 lifespan 的入口,等价真实启动/收尾)。
"""
import socket

import pytest
from sqlalchemy.exc import DBAPIError

import app.tools
from app.core.config import Settings
from app.main import create_app
from app.services.session_store import InMemorySessionStore
from app.services.session_store_mysql import MysqlSessionStore
from tests.fakes import ScriptedChatModel


def _settings(**overrides) -> Settings:
    return Settings(
        _env_file=None,  # 封闭化:防真实 .env 串味
        llm_base_url="https://api.deepseek.com",
        llm_api_key="sk-test",
        llm_model="deepseek-chat",
        **overrides,
    )


def _closed_port() -> int:
    """取一个当前空闲的端口(绑定后立刻释放):保证探活必然连不上,而非撞上真实服务。"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_injected_store_skips_db_entirely(monkeypatch):
    # 注入 store(单测形态):不建引擎、lifespan 不 ping——无 DB 也能进出 lifespan。
    # 用 boom 自证:装配路径若敢建引擎,测试当场炸
    def boom(*args, **kwargs):
        raise RuntimeError("注入 store 后装配不应建引擎")

    monkeypatch.setattr("app.main.create_db_engine", boom)
    store = InMemorySessionStore()
    app = create_app(_settings(), chat_model=ScriptedChatModel(pieces=["ok"]), store=store)
    assert app.state.store is store  # 原样使用注入实例,不另包一层
    async with app.router.lifespan_context(app):
        pass  # 不抛 = 未探活


async def test_default_assembly_owns_db():
    # 不注入 store(生产形态):DB 事实源 MysqlSessionStore,引擎由装配层建
    app = create_app(_settings(), chat_model=ScriptedChatModel(pieces=["ok"]))
    assert isinstance(app.state.store, MysqlSessionStore)


def test_build_tools_names_match_prompt(monkeypatch):
    # prompt 宣告的工具名 ↔ build_tools 实际装配一致:一边加了工具另一边没跟上就红
    # (构造期不触库,session_factory 仅进闭包,传占位对象即可)
    # T13 起 build_tools 调 get_settings():patch app.tools 命名空间里 import 进来的那个名字
    # (而非 app.core.config.get_settings 本体),单测在无 .env 环境也能收集运行(_base_kwargs 封闭模式)
    monkeypatch.setattr(app.tools, "get_settings", lambda: Settings(
        _env_file=None,
        llm_base_url="https://api.deepseek.com",
        llm_api_key="sk-test",
        llm_model="deepseek-chat",
    ))
    from app.tools import build_tools
    from tests.test_prompts import TOOL_NAMES

    tools = build_tools(object(), "1", "能帮我代写论文吗")   # 三位置参形态(G4 user_message)
    assert [t.name for t in tools] == list(TOOL_NAMES)


def test_build_tools_positional_user_message_contract(monkeypatch):
    """G4 位置参契约:main 用 partial(build_tools, session_factory, low_conf_sink=…) 装配,
    ChatService 以 (conversation_id, 用户原话) 两个位置参调用——原话必须落到第 2 位置参
    user_message,关键字装配的 low_conf_sink 不被挤位(错位会静默丢用户原话)。"""
    seen: dict = {}
    monkeypatch.setattr(app.tools, "make_query_faq",
                        lambda session_factory, settings, **kw: seen.update(kw))
    monkeypatch.setattr(app.tools, "get_settings", lambda: Settings(
        _env_file=None, llm_base_url="https://x", llm_api_key="k", llm_model="m"))
    from functools import partial

    from app.tools import build_tools

    builder = partial(build_tools, object(), low_conf_sink="SINK")
    builder("7", "能帮我代写论文吗")   # ChatService 的调用形态:两个位置参
    assert seen == {"low_conf_sink": "SINK", "conversation_id": "7",
                    "user_message": "能帮我代写论文吗"}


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
