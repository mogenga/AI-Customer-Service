# tests/test_observability.py
"""ch09 观测装配:Langfuse 客户端/handler 构造、意图标签、配置与装配接线。

全部 hermetic——不连 Langfuse 服务、不 import 真 langfuse:
- 启用路径用 sys.modules 假包验证调用面(显式传参构造 / handler 子类 run_inline=True /
  propagate_attributes + create_event("intent-tagged") 的标签形状);
- 未启用路径用 sys.modules 缺席自证「不 import、不构造、tag_intent 纯 no-op」。
真链路证据(真 Langfuse 上的 trace/tags/token)在 Task 10 Step 5 冒烟里,不在这份单测。
"""
import logging
import sys
import types

import pytest
from langchain_core.messages import AIMessage

import app.core.observability as observability
import app.main
from app.core.config import Settings
from app.graph.nodes import preprocess as preprocess_mod
from app.graph.state import Toolkit
from app.services.graph_service import GraphChatService
from app.services.session_store import InMemorySessionStore
from tests.fakes import ScriptedChatModel


def _settings(**over) -> Settings:
    kw = {
        "_env_file": None,  # 屏蔽 .env:单测封闭(先例:tests/test_graph_builder.py)
        "llm_base_url": "https://api.test/v1",
        "llm_api_key": "sk-test",
        "llm_model": "test-model",
    }
    kw.update(over)
    return Settings(**kw)


@pytest.fixture(autouse=True)
def _tagging_off():
    """每个用例前后把观测开关复位:单测永不留下 enabled 状态串到下一个用例。"""
    observability._tagging_enabled = False
    yield
    observability._tagging_enabled = False


class _FakeClient:
    """假 Langfuse client:记录 create_event / flush / shutdown 调用面。"""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.calls: list[str] = []
        self.fail_event = False

    def create_event(self, name: str):
        if self.fail_event:
            raise RuntimeError("event boom")
        self.events.append(name)

    def flush(self) -> None:
        self.calls.append("flush")

    def shutdown(self) -> None:
        self.calls.append("shutdown")


def _install_fake_langfuse(monkeypatch, client: _FakeClient) -> dict:
    """把假 langfuse / langfuse.langchain 装进 sys.modules(不 import 真包),返回调用记录。"""
    seen: dict = {"init": [], "propagate": [], "handlers": []}

    class FakeLangfuse:
        def __init__(self, **kwargs):
            seen["init"].append(kwargs)

    class FakeCallbackHandler:
        run_inline = False

        def __init__(self):
            seen["handlers"].append(self)

    class FakePropagation:
        def __init__(self, **kwargs):
            seen["propagate"].append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    module = types.ModuleType("langfuse")
    module.Langfuse = FakeLangfuse
    module.get_client = lambda: client
    module.propagate_attributes = lambda **kwargs: FakePropagation(**kwargs)
    langchain_module = types.ModuleType("langfuse.langchain")
    langchain_module.CallbackHandler = FakeCallbackHandler
    monkeypatch.setitem(sys.modules, "langfuse", module)
    monkeypatch.setitem(sys.modules, "langfuse.langchain", langchain_module)
    seen["HandlerClass"] = FakeCallbackHandler
    return seen


# ── 配置与启用判定 ─────────────────────────────────────────────────────────

def test_settings_langfuse_defaults():
    s = _settings()
    assert (s.langfuse_public_key, s.langfuse_secret_key) == ("", "")
    assert s.langfuse_base_url == "http://localhost:3000"


def test_langfuse_disabled_unless_all_three_keys_present():
    """三配置齐才启用;base_url 有默认值,显式置空也算不齐。"""
    assert observability.langfuse_enabled(_settings()) is False
    assert observability.langfuse_enabled(_settings(langfuse_public_key="pk")) is False
    assert observability.langfuse_enabled(
        _settings(langfuse_public_key="pk", langfuse_secret_key="sk",
                  langfuse_base_url="")) is False
    assert observability.langfuse_enabled(
        _settings(langfuse_public_key="pk", langfuse_secret_key="sk")) is True


def test_build_langfuse_returns_none_and_skips_import_when_disabled(monkeypatch):
    """三配置不齐:不构造、不 import langfuse(真包已安装,故用 sys.modules 缺席自证)。"""
    monkeypatch.delitem(sys.modules, "langfuse", raising=False)
    monkeypatch.delitem(sys.modules, "langfuse.langchain", raising=False)
    assert observability.build_langfuse(_settings()) == (None, None)
    assert "langfuse" not in sys.modules


def test_build_langfuse_explicit_args_and_run_inline_handler(monkeypatch):
    """齐配置:显式传参构造 client(不读 os.environ),handler 是 run_inline=True 子类。"""
    client = _FakeClient()
    seen = _install_fake_langfuse(monkeypatch, client)
    settings = _settings(langfuse_public_key="pk-lf-x", langfuse_secret_key="sk-lf-x",
                         langfuse_base_url="http://127.0.0.1:3000")

    got_client, handler = observability.build_langfuse(settings)

    assert seen["init"] == [{"public_key": "pk-lf-x", "secret_key": "sk-lf-x",
                             "base_url": "http://127.0.0.1:3000"}]
    assert type(got_client).__name__ == "FakeLangfuse"
    assert len(seen["handlers"]) == 1
    assert handler is seen["handlers"][0]
    assert handler.run_inline is True
    # 是 CallbackHandler 的子类(不是直接实例化基类)
    assert type(handler) is not seen["HandlerClass"]
    assert isinstance(handler, seen["HandlerClass"])


# ── 意图标签 ──────────────────────────────────────────────────────────────

def test_tag_intent_noop_when_disabled(monkeypatch):
    """未启用:不抛、不 import langfuse(否则 sys.modules 里会出现它)。"""
    monkeypatch.delitem(sys.modules, "langfuse", raising=False)
    observability.tag_intent("商品咨询", 0.9)
    assert "langfuse" not in sys.modules


def test_tag_intent_writes_metadata_and_tags_via_event(monkeypatch):
    client = _FakeClient()
    seen = _install_fake_langfuse(monkeypatch, client)
    observability._tagging_enabled = True

    observability.tag_intent("商品咨询", 0.873)

    assert seen["propagate"] == [{
        "metadata": {"intent": "商品咨询", "intent_confidence": "0.87"},
        "tags": ["intent:商品咨询"],
    }]
    assert client.events == ["intent-tagged"]


def test_tag_intent_skips_empty_intent(monkeypatch):
    client = _FakeClient()
    seen = _install_fake_langfuse(monkeypatch, client)
    observability._tagging_enabled = True

    observability.tag_intent("", 0.5)
    observability.tag_intent(None, 0.5)

    assert seen["propagate"] == [] and client.events == []


def test_tag_intent_failure_only_warns(monkeypatch, caplog):
    client = _FakeClient()
    client.fail_event = True
    _install_fake_langfuse(monkeypatch, client)
    observability._tagging_enabled = True

    with caplog.at_level(logging.WARNING, logger="app.core.observability"):
        observability.tag_intent("物流", 0.9)   # 不抛

    assert any("tag_intent" in r.getMessage() for r in caplog.records)


# ── 关闭 ─────────────────────────────────────────────────────────────────

def test_shutdown_langfuse_flushes_then_swallows(monkeypatch, caplog):
    observability._tagging_enabled = True
    client = _FakeClient()

    observability.shutdown_langfuse(client)
    assert client.calls == ["flush", "shutdown"]
    assert observability._tagging_enabled is False

    observability.shutdown_langfuse(None)   # 未配置:no-op

    class _Boom:
        def flush(self):
            raise RuntimeError("langfuse down")

    with caplog.at_level(logging.WARNING, logger="app.core.observability"):
        observability.shutdown_langfuse(_Boom())   # 异常只 WARN,不拦住关停
    assert any("shutdown" in r.getMessage() for r in caplog.records)


# ── 服务层 config 与节点标签 ──────────────────────────────────────────────

def test_graph_service_config_carries_run_name_and_session():
    service = GraphChatService(None, None, _settings(), None)   # _config 不碰 graph/store
    cfg = service._config("88", Toolkit([], None, None))

    assert cfg["recursion_limit"] == 50
    assert cfg["run_name"] == "chat-turn"
    assert cfg["metadata"] == {"langfuse_session_id": "88"}
    assert cfg["configurable"]["thread_id"] == "88"


async def test_classify_intent_tags_intent_after_logging(monkeypatch):
    calls: list = []
    monkeypatch.setattr(preprocess_mod, "tag_intent", lambda i, c: calls.append((i, c)))
    model = ScriptedChatModel(
        scripted=[AIMessage(content='{"intent": "物流", "confidence": 0.8}')])
    node = preprocess_mod.make_classify_intent(model)

    out = await node({"user_message": "订单到哪了", "model_history": []})

    assert out["intent"] == "物流"
    assert calls == [("物流", 0.8)]


async def test_classify_intent_tags_fallback_intent(monkeypatch):
    calls: list = []
    monkeypatch.setattr(preprocess_mod, "tag_intent", lambda i, c: calls.append((i, c)))
    node = preprocess_mod.make_classify_intent(ScriptedChatModel(fail_at=0))

    out = await node({"user_message": "x", "model_history": []})

    assert out["intent"] == "其他"
    assert calls == [("其他", 0.0)]


# ── 装配面 ───────────────────────────────────────────────────────────────

def _chitchat_model() -> ScriptedChatModel:
    return ScriptedChatModel(
        scripted=[AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')])


async def test_assembly_mounts_handler_and_shuts_down_at_lifespan(monkeypatch):
    """齐配置:生产装配把 handler 作为 callbacks 传进 build_graph(编译时挂一次),
    lifespan 收尾 flush + shutdown。InMemory 形态也能验(观测装配不依赖 DB)。"""
    client = _FakeClient()
    handler = object()
    monkeypatch.setattr(app.main, "build_langfuse", lambda settings: (client, handler))
    seen: dict = {}
    real_build_graph = app.main.build_graph

    def spy_build_graph(**kwargs):
        seen.update(kwargs)
        return real_build_graph(**kwargs)

    monkeypatch.setattr(app.main, "build_graph", spy_build_graph)

    application = app.main.create_app(
        _settings(langfuse_public_key="pk-lf-x", langfuse_secret_key="sk-lf-x"),
        chat_model=_chitchat_model(), store=InMemorySessionStore())
    assert seen["callbacks"] == [handler]

    async with application.router.lifespan_context(application):
        pass
    assert client.calls == ["flush", "shutdown"]


def test_assembly_without_keys_mounts_nothing(monkeypatch):
    """三配置不齐:build_graph 收 callbacks=None,且整个装配不 import langfuse。"""
    monkeypatch.delitem(sys.modules, "langfuse", raising=False)
    monkeypatch.delitem(sys.modules, "langfuse.langchain", raising=False)
    seen: dict = {}
    real_build_graph = app.main.build_graph

    def spy_build_graph(**kwargs):
        seen.update(kwargs)
        return real_build_graph(**kwargs)

    monkeypatch.setattr(app.main, "build_graph", spy_build_graph)

    app.main.create_app(_settings(), chat_model=_chitchat_model(),
                        store=InMemorySessionStore())

    assert seen["callbacks"] is None
    assert "langfuse" not in sys.modules
