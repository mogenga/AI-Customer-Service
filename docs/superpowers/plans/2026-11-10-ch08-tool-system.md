# ch08 即插即用工具系统 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把工具层升级为注册中心 + 统一执行引擎 + 审计留痕 + MCP 接入 + 工单确认流。

**Architecture:** 进程内 `ToolSpec` 注册表(插件目录启动快照 + 每轮覆盖;MCP 每轮现问现拿)产出 `Toolkit`;所有模型发起的工具调用经重写后的 `ToolRegistry`(jsonschema 校验 → 读写权限门 → 超时/重试分诊 → 格式化 → 审计);写工具 `create_ticket` 经独立 `ticket_confirm` 节点的 LangGraph interrupt 前置确认。

**Tech Stack:** Python 3.12 / FastAPI / LangChain 1.4 / LangGraph 1.2 / mcp 1.30.0(`>=1.24,<2`) / langchain-mcp-adapters 0.3.2 / jsonschema 4.26 / SQLAlchemy 2 / MySQL 8

> **依赖勘误(2026-11-11,Task 1 执行中实证)**:`langchain-mcp-adapters` 任何已发布版本都不支持 mcp 2.x(0.3.1 元数据无上界锁但代码 v1-only;0.3.2 显式 `<2`)。Task 1 已钉死 `mcp>=1.24,<2` + `adapters==0.3.2`,实测两 import 均通。Task 9 的 Server 因此用 mcp 1.x 的 `FastMCP`(见该任务勘误)。

**Spec:** `docs/superpowers/specs/2026-11-10-ch08-tool-system-design.md`

## Global Constraints

- 工具执行契约不变:`ToolRegistry.execute` 永不向编排层抛异常,任何失败兜成错误 JSON 文本的 `ToolMessage`。
- 审计写失败只 `logger.warning`,绝不反过来拦工具执行;`tool_audit_logs` 不挂外键。
- 写工具(当前仅 `create_ticket`)参数合法时引擎不直接执行,必须有 `confirmed is True`;写操作 `retry_count` 恒 0。
- MCP 工具一律 `kind="read"`;权限只认本侧规则,不读 Server 描述。
- 清单内不允许重名:同名 MCP 工具覆盖内置并 WARN。
- JSON 序列化一律 `ensure_ascii=False`。
- 内置插件 `build(ctx)` 必须纯构造、零外呼、零阻塞。
- 既有测试兼容:`Toolkit([], None, None)` 位置参形态必须继续可用。
- 涉及库用法先经 Context7 核对(工作要求 3);已核版本在 Tech Stack。
- 前端预览卡片按 Vibe Coding 直接做,不写前端单测;后端一切照 TDD。

## Review Focus

1. **写工具在挂起中被用户放弃**(发新消息丢弃 thread):必须有「权限拒绝」审计,不能静默消失 → Task 6 测试。
2. **写工具之后同批未执行的 tool_calls**:必须合成 `{"error":"cancelled"}` 回执,否则下一轮上游 400 → Task 7 测试。
3. **MCP Server 未启动 / 刷新超时**:客服服务必须照常起、沿用上次快照,不能每轮抛错 → Task 9 测试。
4. **审计写入失败**(DB 不可达):工具执行照常返回 → Task 5 测试。
5. **`tool_specs` 缺省时的旧 Toolkit**(裸 fake 工具):按 builtin/只读兜底,旧单测行为不变 → Task 5 测试。

---

### Task 1: 依赖、配置项与审计表 ORM

**Files:**
- Modify: `pyproject.toml`(dependencies 加 `mcp>=2.3`, `langchain-mcp-adapters>=0.3.1`)
- Modify: `app/core/config.py`(追加 ch08 四键)
- Modify: `.env.example`(追加 ch08 段)
- Modify: `app/db/models.py`(追加 `ToolAuditLogORM`)
- Modify: `sql/ch08.sql`(已存在,不改;ORM 对齐它)
- Test: `tests/test_config.py`(追加断言), `tests/test_orm_models.py`(追加断言)

**Interfaces:**
- Produces: `Settings.mcp_logistics_url: str = "http://127.0.0.1:8765/mcp"`, `Settings.mcp_after_sales_url: str = "http://127.0.0.1:8766/mcp"`, `Settings.mcp_tool_list_timeout_seconds: float = 5.0`, `Settings.mcp_call_timeout_seconds: float = 10.0`;`ToolAuditLogORM`(表 tool_audit_logs,字段逐字对齐 sql/ch08.sql)。

- [ ] **Step 1: 写失败测试** — `tests/test_config.py` 追加:

```python
def test_ch08_mcp_defaults():
    s = _base()  # 该文件既有封闭构造 helper
    assert s.mcp_logistics_url == "http://127.0.0.1:8765/mcp"
    assert s.mcp_after_sales_url == "http://127.0.0.1:8766/mcp"
    assert s.mcp_tool_list_timeout_seconds == 5.0
    assert s.mcp_call_timeout_seconds == 10.0
```

`tests/test_orm_models.py` 追加:

```python
def test_tool_audit_log_orm_columns():
    from app.db.models import ToolAuditLogORM
    cols = set(ToolAuditLogORM.__table__.columns.keys())
    assert cols == {"id", "conversation_id", "tool_call_id", "tool_name", "tool_source",
                    "mcp_server", "arguments", "result_summary", "status", "error_message",
                    "retry_count", "duration_ms", "created_at"}
```

- [ ] **Step 2: 跑测试确认失败** — `uv run pytest tests/test_config.py tests/test_orm_models.py -v` → FAIL(AttributeError / ImportError)。
- [ ] **Step 3: 实现** — `pyproject.toml` 依赖加两包;`config.py` 按 `── ch08:工具系统与 MCP ──` 注释段加四键;`models.py` 追加 `ToolAuditLogORM`(BIGINT unsigned 主键、`ENUM("成功","失败","超时","校验拦下","权限拒绝")`、`ENUM("builtin","mcp")`、`JSON` arguments、`TINYINT(unsigned=True)` retry_count、`INTEGER(unsigned=True)` duration_ms、`server_default=func.now()`)。`.env.example` 追加:

```bash
# ── ch08:工具系统与 MCP 接入 ──
# MCP_LOGISTICS_URL=http://127.0.0.1:8765/mcp
# MCP_AFTER_SALES_URL=http://127.0.0.1:8766/mcp
# MCP_TOOL_LIST_TIMEOUT_SECONDS=5.0
# MCP_CALL_TIMEOUT_SECONDS=10.0
```

- [ ] **Step 4: 跑测试确认通过** — 同上命令 → PASS。
- [ ] **Step 5: Commit** — `git add -A && git commit -m "feat(ch08): MCP 依赖、配置项与 tool_audit_logs ORM"`

---

### Task 2: ToolSpec / ToolCatalog / 插件发现

**Files:**
- Create: `app/tools/catalog.py`
- Create: `app/tools/plugins/__init__.py`(空文件 + docstring)
- Test: `tests/test_tool_catalog.py`

**Interfaces:**
- Produces:
  - `PluginContext` frozen dataclass:`settings: Settings`, `session_factory: object | None = None`, `conversation_id: str | None = None`。
  - `ToolSpec` frozen dataclass:`name: str`, `description: str`, `parameters: dict`, `kind: Literal["read","write"]`, `source: Literal["builtin","mcp"]`, `mcp_server: str | None`, `tool: BaseTool`。
  - `ToolSpec.make(tool: BaseTool, *, kind="read", source="builtin", mcp_server=None) -> ToolSpec`(类方法:description 取 `tool.description`,parameters 取 `tool.args_schema.model_json_schema()`;args_schema 缺省/非 pydantic → 报 ValueError)。
  - `ToolCatalog(specs: Iterable[ToolSpec])`:`register(spec)`(重名覆盖、同 source 重名 WARN)、`get(name) -> ToolSpec | None`、`names() -> list[str]`、`list() -> list[ToolSpec]`(登记序)。
  - `discover_plugins() -> list[Callable[[PluginContext], list[ToolSpec]]]`:pkgutil 扫 `app/tools/plugins/`,模块有 `build` 才收;导入异常 ERROR 跳过。
- Consumes: Task 1 的 `Settings`。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_tool_catalog.py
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


def test_catalog_mcp_overrides_builtin():
    builtin = ToolSpec.make(read_thing, source="builtin")
    mcp = ToolSpec.make(read_thing, source="mcp", mcp_server="logistics")
    catalog = ToolCatalog([builtin])
    catalog.register(mcp)
    assert catalog.get("read_thing").source == "mcp"
    assert catalog.names() == ["read_thing"]


def test_discover_plugins_finds_build_and_skips_broken(monkeypatch):
    monkeypatch.setattr("app.tools.catalog.pkgutil.iter_modules",
                        lambda pkg: [("a", False), ("b", False), ("c", False)])
    monkeypatch.setattr("app.tools.catalog.importlib.import_module",
                        lambda name: (_ for _ in ()).throw(RuntimeError("boom"))
                        if name.endswith("b") else type("M", (), {"build": lambda ctx: []}))
    assert len(discover_plugins()) == 2   # a、c 有 build;b 导入失败被跳过
```

- [ ] **Step 2: 跑测试确认失败** — `uv run pytest tests/test_tool_catalog.py -v` → FAIL(ModuleNotFoundError)。
- [ ] **Step 3: 实现 `app/tools/catalog.py`** — 构造器三样校验:`if not (name and description and isinstance(parameters, dict) and parameters)` 拼出的 spec 不合法就 `raise ValueError`;`model_json_schema()` 调用异常兜成 ValueError。`register` 遇到已存在的同名 spec:两个都是 mcp 或都是 builtin → `logger.warning`;新的是 mcp、旧的是 builtin → warning + 覆盖(语义同「MCP 覆盖内置」)。
- [ ] **Step 4: 跑测试确认通过** — 同上 → PASS。
- [ ] **Step 5: Commit** — `git commit -m "feat(ch08): ToolSpec/ToolCatalog 与插件发现"`

---

### Task 3: 内置插件(业务工具迁入 + create_ticket 写工具)

**Files:**
- Create: `app/tools/plugins/business.py`
- Create: `app/tools/plugins/ticketing.py`
- Test: `tests/test_plugins_builtin.py`

**Interfaces:**
- Produces:
  - `app.tools.plugins.business.build(ctx) -> list[ToolSpec]`:登记 `query_order`、`query_product`(re-export `app.tools.ecommerce` 原件,`kind="read"`)。**`query_logistics` 不登记**(下线,由 MCP 接管同名)。
  - `app.tools.plugins.ticketing.build(ctx) -> list[ToolSpec]`:登记 `create_ticket`(`kind="write"`)。`ctx.session_factory` 或 `ctx.conversation_id` 缺失 → 返回 `[]`(启动快照形态,该工具在无 DB 上下文时代缺席,启动不报错);两者在场 → `app.tools.ticketing.make_create_ticket(ctx.session_factory, int(ctx.conversation_id))` 包成 spec。
- Consumes: Task 2 的 ToolSpec/PluginContext。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_plugins_builtin.py
import json
from app.core.config import Settings
from app.tools.catalog import PluginContext
from app.tools.plugins import business, ticketing


def _settings():
    return Settings(_env_file=None, llm_base_url="https://api.test/v1",
                    llm_api_key="sk-test", llm_model="test-model")


def test_business_registers_order_and_product_only():
    specs = business.build(PluginContext(_settings()))
    assert [s.name for s in specs] == ["query_order", "query_product"]
    assert all(s.kind == "read" and s.source == "builtin" for s in specs)


async def test_ticketing_absent_without_context_present_with_it():
    assert ticketing.build(PluginContext(_settings())) == []
    spec = ticketing.build(PluginContext(_settings(), session_factory=object(),
                                         conversation_id="7"))[0]
    assert spec.kind == "write" and spec.name == "create_ticket"
    assert "工单" in spec.description
    assert set(spec.parameters["properties"]) == {"description", "ticket_type"}
    assert spec.parameters["required"] == ["description", "ticket_type"]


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
```

- [ ] **Step 2: 跑测试确认失败** — `uv run pytest tests/test_plugins_builtin.py -v` → FAIL。
- [ ] **Step 3: 实现两个插件模块** — `business.py` 直接 `from app.tools.ecommerce import query_order, query_product`,返回两个 `ToolSpec.make(t, source="builtin")`。`ticketing.py` 缺上下文返回 `[]`;在场则调工厂、包 spec(description 取工具本体 docstring 的第一段,包含「工单类型」「问题描述」)。`ticket_type` 在 `make_create_ticket` 里已是 `Literal["售后","投诉","咨询"]`,JSON Schema 天然带 enum。
- [ ] **Step 4: 跑测试确认通过** — 同上 → PASS。
- [ ] **Step 5: Commit** — `git commit -m "feat(ch08): 内置插件 query_order/query_product/create_ticket"`

---

### Task 4: ToolAuditRepo(审计落库)

**Files:**
- Create: `app/tools/audit.py`
- Test: `tests/test_tool_audit_repo.py`(纯 fake session 单测), `tests/test_tool_audit_integration.py`(集成,真 MySQL)

**Interfaces:**
- Produces: `ToolAuditRepo(session_factory).log(*, conversation_id: str | None, tool_call_id: str | None, tool_name: str, tool_source: str, mcp_server: str | None, arguments: dict | None, result_summary: str | None, status: str, error_message: str | None, retry_count: int, duration_ms: int | None) -> None`——单条 INSERT + commit,自身不吞异常(吞在引擎侧);`conversation_id` 非数字串 → 存 NULL;`result_summary` 截 500 字符;`error_message` 截 512。
- Consumes: Task 1 的 `ToolAuditLogORM`。

- [ ] **Step 1: 写失败测试(单测)**

```python
# tests/test_tool_audit_repo.py
from unittest.mock import AsyncMock, MagicMock
from app.tools.audit import ToolAuditRepo


async def test_log_maps_fields_and_truncates():
    session = MagicMock()
    session.commit = AsyncMock()
    factory = MagicMock()
    factory.return_value.__aenter__ = AsyncMock(return_value=session)
    factory.return_value.__aexit__ = AsyncMock(return_value=False)
    repo = ToolAuditRepo(factory)
    await repo.log(conversation_id="7", tool_call_id="c1", tool_name="query_order",
                   tool_source="builtin", mcp_server=None, arguments={"order_id": "1"},
                   result_summary="x" * 900, status="成功", error_message=None,
                   retry_count=2, duration_ms=31)
    row = session.add.call_args.args[0]
    assert row.conversation_id == 7 and row.retry_count == 2
    assert len(row.result_summary) == 500
    session.commit.assert_awaited_once()


async def test_log_non_numeric_conversation_is_null():
    ...  # conversation_id="abc" → row.conversation_id is None
```

- [ ] **Step 2: 跑测试确认失败** — FAIL。
- [ ] **Step 3: 实现 `app/tools/audit.py`** — `session_factory` 形态与既有仓储一致(`async with session_factory() as session`);`int()` 转换用 try/except(isdigit 会放过上标数字,先例 `routes_tickets.py`)。
- [ ] **Step 4: 跑测试确认通过** — PASS。
- [ ] **Step 5: 写集成测试** — `tests/test_tool_audit_integration.py`(标 `@pytest.mark.integration`,用 `session_factory` fixture):落一条后 `SELECT * FROM tool_audit_logs WHERE tool_call_id='ch08_test'`,断言中文 status 不乱码、JSON arguments 可取、`conversation_id` 可 NULL;测试末尾 DELETE 自己那条。
- [ ] **Step 6: 跑集成测试** — `docker compose up -d` 且 `docker exec -i cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service < sql/ch08.sql` 后 `uv run pytest tests/test_tool_audit_integration.py -v` → PASS;MySQL 未起自动 skip。
- [ ] **Step 7: Commit** — `git commit -m "feat(ch08): ToolAuditRepo 审计落库"`

---

### Task 5: 执行引擎重写(ToolRegistry)

**Files:**
- Modify: `app/tools/registry.py`(内部重写,类名/文件保留)
- Test: `tests/test_tool_registry.py`(既有用例保行为 + 追加用例)

**Interfaces:**
- Produces:
  - `ToolRegistry(tools, timeout_seconds=5.0, max_retries=2, retry_delay_seconds=0.3, timeouts=None, specs: dict[str, ToolSpec] | None = None, audit: ToolAuditHook | None = None)`。
  - `async execute(tool_call: dict, *, conversation_id: str | None = None, confirmed: bool = False) -> tuple[ToolMessage, bool]`。
  - `ToolAuditHook = Callable[..., Awaitable[None]]`(签名 = `ToolAuditRepo.log` 的关键字参数,用 `**kwargs` 收)。
  - 错误码:未知工具 `unknown_tool`;Schema 拦下 `invalid_args`(detail 为逐字段中文说明);权限拒绝 `permission_denied`;真故障 `tool_failed`;超时 `timeout`。
  - 审计 `status` 映射:成功→「成功」;`invalid_args`→「校验拦下」;`permission_denied`→「权限拒绝」;`timeout`→「超时」;其余失败→「失败」。
- Consumes: Task 2 `ToolSpec`, Task 4 `ToolAuditRepo`(鸭子类型注入)。

- [ ] **Step 1: 先跑既有测试拿到基线** — `uv run pytest tests/test_tool_registry.py -v` → 全 PASS(重写前)。
- [ ] **Step 2: 写失败测试(追加到同文件)**

```python
from app.tools.catalog import ToolSpec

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
```

- [ ] **Step 3: 跑新测试确认失败** — 新用例 FAIL(参数不认识 / 行为未实现),既有用例仍 PASS。
- [ ] **Step 4: 重写 `app/tools/registry.py`** — 执行序:查工具 → 取 spec(缺省合成 `kind=read, source=builtin`)→ `jsonschema.Draft202012Validator(spec.parameters).iter_errors(args)` 逐条收集(中文描述:字段路径 + 约束名 + 要求值)→ 权限门 → 尝试循环(`asyncio.wait_for`;`except asyncio.TimeoutError` 单独识别;`except Exception` 里用 `isinstance(exc, (asyncio.TimeoutError, ConnectionError, OSError))` 判暂时性,`httpx.TransportError` 用 try-import 判断)→ 结果格式化(`str` 原样,否则 `json.dumps(..., ensure_ascii=False)`)→ 审计一次(成功/失败都记,`duration_ms` 用 `time.monotonic`)。`max_retries` 对写操作强制 0。审计回调异常 `logger.warning`。
- [ ] **Step 5: 跑全部 registry 测试** — `uv run pytest tests/test_tool_registry.py -v` → 全 PASS(新旧)。
- [ ] **Step 6: Commit** — `git commit -m "feat(ch08): 执行引擎——校验/权限/超时重试分诊/审计"`

---

### Task 6: AppPluginRuntime + MCP 清单源 + Toolkit 装配(async builder)

**Files:**
- Create: `app/tools/runtime.py`
- Create: `app/tools/mcp_client.py`
- Modify: `app/tools/__init__.py`(`make_toolkit_builder` 改 async,产出 `tool_specs`)
- Modify: `app/graph/state.py`(`Toolkit` 尾部加 `tool_specs`)
- Test: `tests/test_tool_runtime.py`, `tests/test_tool_mcp_client.py`, `tests/test_app_assembly.py`(改 async)

**Interfaces:**
- Produces:
  - `AppPluginRuntime(settings, session_factory=None)`:`.startup_catalog() -> ToolCatalog`(导入插件 → build(PluginContext(settings)) → 快照缓存,幂等);`.round_catalog(conversation_id: str | None) -> ToolCatalog`(复制启动快照 + 每插件用 `PluginContext(settings, session_factory, conversation_id)` 重 build 覆盖同名项)。
  - `MCPToolSource(settings)`:`.specs() -> list[ToolSpec]`(async;并行 `get_tools(server_name=n)` 两次,逐 spec 标 `mcp_server`;任一 Server 失败/超时 → 用该 Server 上次成功快照,WARN;从无成功 → 该 Server 空清单)。
  - `Toolkit.tool_specs: dict[str, ToolSpec] | None = None`(尾部追加)。
  - `make_toolkit_builder(session_factory, settings, low_conf_sink=None, *, mcp_source=None) -> Callable[[str, str], Awaitable[Toolkit]]`。
- Consumes: Task 2/3/5。

- [ ] **Step 1: 写失败测试(runtime)**

```python
# tests/test_tool_runtime.py
async def test_round_catalog_rebuilds_with_conversation(tmp_path, monkeypatch):
    """每轮 build 带本轮 conversation_id;启动快照不绑会话。"""
    ...  # monkeypatch catalog.discover_plugins 返回一个记录 ctx 的 fake 插件
    runtime = AppPluginRuntime(_settings(), session_factory=object())
    startup = runtime.startup_catalog()
    per_round = runtime.round_catalog("42")
    assert seen_ctxs[0].conversation_id is None      # startup
    assert seen_ctxs[-1].conversation_id == "42"     # round
    assert per_round.names() and startup.names()     # 两者非空


async def test_round_catalog_keeps_tool_when_rebuild_returns_empty(monkeypatch):
    """插件本轮 build 返回空(上下文暂缺)→ 保留启动快照项,不清空清单。"""
```

- [ ] **Step 2: 写失败测试(mcp_client)**

```python
# tests/test_tool_mcp_client.py
async def test_specs_marks_server_and_merges(monkeypatch):
    """fake MultiServerMCPClient:两 Server 各回一个工具,specs() 来源标注正确。"""
    ...  # monkeypatch app.tools.mcp_client.MultiServerMCPClient


async def test_server_down_keeps_snapshot(monkeypatch):
    """第一次成功 → 第二次该 Server 抛错 → 仍返回上次快照工具(Review Focus 3)。"""


async def test_server_never_up_returns_empty_no_raise(monkeypatch):
    """从没连上 → 空清单,不抛异常。"""
```

- [ ] **Step 3: 跑测试确认失败** — FAIL。
- [ ] **Step 4: 实现 `runtime.py` 与 `mcp_client.py`** — `MCPToolSource` 构造一次 `MultiServerMCPClient({name: {"transport": "streamable_http", "url": ...}})`,两 Server 名固定 `logistics` / `after_sales`;`asyncio.wait_for(..., settings.mcp_tool_list_timeout_seconds)` 包整轮刷新;spec 构造用 `ToolSpec.make(t, source="mcp", mcp_server=name)`(adapters 转出的 BaseTool 有 `args_schema`)。`AppPluginRuntime.round_catalog` 复制快照后逐插件 build,空列表不清掉快照项。
- [ ] **Step 5: 改 `Toolkit` 与 `make_toolkit_builder`** — builder 变 async:runtime.round_catalog(cid) + mcp_source.specs() + 合并(重名 MCP 覆盖内置,`logger.warning`)→ Toolkit(business_tools=合并后所有 tool、tool_specs=name→spec、query_faq=每轮工厂、after_sales_retrieve、low_conf_sink、order_options)。
- [ ] **Step 6: 改调用面** — `GraphChatService.stream_reply`/`stream_resume` 的 `toolkit = self.toolkit_builder(...)` → `await self.toolkit_builder(...)`;`app/main.py` 生产 builder 保持返回协程(已 async);`tests/test_app_assembly.py` 的 `builder(...)` 调用改 `await builder(...)`;`tests/test_chat_api.py` 的 lambda 改 async def;`evals/run_tool_eval.py` 与其它直接调用点同步扫一遍(`grep -rn "toolkit_builder("`)。
- [ ] **Step 7: 全量跑** — `uv run pytest tests/ -v` → 全 PASS(机械改动后)。
- [ ] **Step 8: Commit** — `git commit -m "feat(ch08): 插件两段运行时 + MCP 清单源 + async toolkit builder"`

---

### Task 7: tools 节点改造 + ticket_confirm 节点 + 图接线

**Files:**
- Modify: `app/graph/nodes/agent.py`
- Modify: `app/graph/state.py`(`pending_write_tool_call: dict | None`)
- Modify: `app/graph/builder.py`(新节点 + 两条边)
- Modify: `app/services/graph_service.py`(chat_input 补新键)
- Test: `tests/test_graph_agent.py`(追加), `tests/test_graph_builder.py`(追加)

**Interfaces:**
- Produces:
  - `TICKET_CONFIRM_NODE = "ticket_confirm"`;`route_after_tools(state) -> "ticket_confirm" | "agent"`(看 `pending_write_tool_call`)。
  - `make_ticket_confirm_node(settings)` 返回节点:`interrupt({"type": "ticket_preview", "ticket_type": ..., "description": ...})`;resume 归一(仅 `{"confirmed": True}` 放行)→ 引擎 `confirmed=True` 执行 → 返回 `{"messages":[...], "turn_messages":[...], "pending_write_tool_call": None}`。
  - `tools` 节点新行为:逐个 tool_call,遇到 `kind=="write"` 的 spec → 参数先用 `jsonschema` 校验(复用引擎的校验函数,校验失败走 `invalid_args` 回执)、合法则存 `pending_write_tool_call`、给后续未执行调用合成 `{"error": "cancelled", "detail": "已转建单确认,本次未执行"}` 回执并 `break`。
  - `ChatGraphState` 新键 `pending_write_tool_call: dict | None`。
  - **审计接线**:`make_tools_node` / `make_ticket_confirm_node` 增加可选 `audit=None` 形参(签名 = `ToolAuditRepo.log` 的关键字参数),构造引擎时同时传 `specs=toolkit.tool_specs`、`audit=audit`、`timeouts`(query_faq 类长工具沿用 `faq_tool_timeout_seconds` 覆盖表,MCP 工具用 `mcp_call_timeout_seconds` 覆盖);`build_graph` 增加 `audit=None` 透传;`app/main.py` 传 `ToolAuditRepo(session_factory)`。
- Consumes: Task 5 引擎、Task 2 ToolSpec。

- [ ] **Step 1: 写失败测试(tools 节点)**

```python
async def test_tools_defers_write_and_synthesizes_cancelled_receipts():
    """Review Focus 2:写工具被暂存,其后的调用合成 cancelled 回执,不进状态丢孤儿。"""
    ...  # Toolkit(business_tools=[read_tool, write_tool, other_read], tool_specs={...})
    out = await node(state_with_three_calls, config, writer.append)
    assert out["pending_write_tool_call"]["name"] == "create_ticket"
    ids = {m.tool_call_id: m for m in out["messages"]}
    assert "已转建单确认" in ids["call_3"].content      # 后续调用被合成回执
    assert "call_2" not in ids                          # 写工具本身不出回执,等确认节点
    assert writer_events == [{"type": "tool", "name": "query_order", "status": "running"}, ...]


async def test_tools_invalid_write_args_rejected_without_preview():
    """写工具参数不合法 → 回 invalid_args,不暂存(不弹卡片)。"""


async def test_ticket_confirm_executes_on_confirmed(monkeypatch):
    """resume {"confirmed": True} → 引擎 confirmed=True → ToolMessage 回灌,清空 pending。"""


async def test_ticket_confirm_rejects_on_cancel(monkeypatch):
    """resume {"confirmed": False} / 垃圾 → ToolMessage 取消话术 + 审计「权限拒绝」。"""


async def test_ticket_confirm_no_writer_before_interrupt():
    """interrupt 前零 writer(复用 ch06 订单卡片的探针写法)。"""
```

- [ ] **Step 2: 跑测试确认失败** — FAIL。
- [ ] **Step 3: 实现节点与路由** — `ticket_confirm` 的 `_interrupt = interrupt` 模块级间接引用(先例 `after_sales` 的 monkeypatch 注入口);审计经 `ToolRegistry` 拿到(引擎内执行时落);取消分支用 `ToolRegistry.execute(..., confirmed=False)` 触发引擎的权限拒绝 + 审计,再覆写回执文案「用户取消了本次建单」——**不要**在节点里手写审计(单一审计路径)。
- [ ] **Step 4: 图接线** — `builder.add_node("ticket_confirm", make_ticket_confirm_node(settings))`;`add_conditional_edges("tools", route_after_tools)`(替换原 `add_edge("tools", "agent")`);`add_edge("ticket_confirm", "agent")`。`graph_service` 的 `chat_input` 补 `"pending_write_tool_call": None`。
- [ ] **Step 5: 改 agent 节点绑定面** — 所有路(含 after_sales)绑 `list(toolkit.business_tools) + [suggest_actions]`;仅 `over_limit` 时只绑 `suggest_actions`。删除 `state.get("route") == "after_sales"` 分支条件(保留 over_limit)。
- [ ] **Step 6: 全量跑** — `uv run pytest tests/test_graph_agent.py tests/test_graph_builder.py tests/test_graph_service.py -v` → PASS。
- [ ] **Step 7: Commit** — `git commit -m "feat(ch08): 写工具确认流——ticket_confirm 节点与图接线"`

---

### Task 8: 放弃预览补审计 + 服务层中断翻译分派

**Files:**
- Modify: `app/services/graph_service.py`
- Modify: `app/graph/nodes/agent.py`(导出 interrupt value 的键常量)
- Test: `tests/test_graph_service.py`(追加)

**Interfaces:**
- Produces:
  - `_stream_events` 的中断翻译:按 `value.get("type")` 分派 → `"order_options"`(现有语义)或 `"ticket_preview"`(新帧:`{"type": "ticket_preview", "conversation_id": cid, "ticket_type": ..., "description": ...}`);未知类型 WARN + 不发该事件但仍标记 `paused=True`(线程确实挂起,后续 resume 才可续)。
  - `_discard_pending_interrupt` 增强:删 thread 前先读 `snapshot.get("pending_write_tool_call")`(从 `aget_state` 拿),非空 → 审计一条「权限拒绝」(`error_message="用户放弃确认"`)。
- **追加(服务层直调工具的审计边界)**:`after_sales_fetch_order` 与 `retrieve_knowledge` 是程序内部直调,不落审计(spec D6);但 `after_sales_fetch_order` 构造的 `ToolRegistry` 若不传 `specs` 也能跑——保持现状即可,只改签名兼容(`execute` 新参数都有默认值)。
- Consumes: Task 7 节点、Task 4 repo。

- [ ] **Step 1: 写失败测试**

```python
async def test_ticket_preview_translated_from_interrupt():
    """updates 流 __interrupt__ value type=ticket_preview → 事件帧字段齐全。"""


async def test_unknown_interrupt_type_dropped():
    """value type=foo → 不发事件,不暂停? 仍标记 paused(线程确实挂起)。"""


async def test_abandoned_preview_audited_as_permission_denied():
    """Review Focus 1:checkpoint 有 pending_write_tool_call → 发新消息 →
    审计收到 status=「权限拒绝」,error_message 含「放弃」;thread 照常删除。"""
```

- [ ] **Step 2: 跑测试确认失败** — FAIL。
- [ ] **Step 3: 实现** — `_discard_pending_interrupt` 签名改为接收 snapshot 或自行 `aget_state`;审计依赖由 `GraphChatService.__init__` 可选注入(`audit_repo=None` → 不审计,兼容既有单测构造),`app/main.py` 生产形态传 `ToolAuditRepo(session_factory)`。
- [ ] **Step 4: 全量跑** — `uv run pytest tests/test_graph_service.py tests/test_chat_api.py -v` → PASS。
- [ ] **Step 5: Commit** — `git commit -m "feat(ch08): 中断帧分派与放弃预览的权限拒绝审计"`

---

### Task 9: MCP Server 两个(物流 / 售后)

**Files:**
- Create: `mcp_servers/__init__.py`
- Create: `mcp_servers/logistics_server.py`
- Create: `mcp_servers/after_sales_server.py`
- Create: `scripts/run_mcp_servers.ps1`(可选便捷脚本:`Start-Process` 起两个)
- Test: `tests/test_mcp_servers.py`(直接 import 工具函数断言出参,不起进程)

**Interfaces:**
- Produces:
  - `mcp_servers/logistics_server.py`:`mcp = FastMCP("logistics", port=8765)`(mcp 1.x:port 进构造器,不进 run);`@mcp.tool() async def query_logistics(order_id: str) -> str` 复用 `app.tools.mock_data.random_logistics`,`json.dumps(...ensure_ascii=False)`;`if __name__ == "__main__": mcp.run(transport="streamable-http")`。
  - `mcp_servers/after_sales_server.py`:`mcp = FastMCP("after_sales", port=8766)`;`query_warranty(order_id)`、`query_return_progress(order_id)` 各返回中文 mock(订单不存在 → `{"error": "order_not_found", ...}`);`mcp.run(transport="streamable-http")`。
- Consumes: 无(独立进程)。

- [ ] **Step 1: 用已安装的 mcp 1.30.0 核一遍 `FastMCP` 签名** — `uv run python -c "from mcp.server.fastmcp import FastMCP; import inspect; print(inspect.signature(FastMCP.__init__)); print(inspect.signature(FastMCP.run))"`:确认 port 在构造器、`run(transport="streamable-http")` 无 port 参数。**不换库、不改传输**。
- [ ] **Step 2: 写失败测试** — 直接调用工具函数的 `fn`(SDK 装饰器保留原函数时用 `.fn` 或底层 `__wrapped__`;以实际形态为准):

```python
async def test_logistics_tool_matches_builtin_shape():
    from mcp_servers.logistics_server import query_logistics
    data = json.loads(await _call(query_logistics, {"order_id": "1001"}))
    assert data["carrier"] and data["tracking_no"].startswith("SF")
    assert data["events"][0]["status"] == "已签收"      # 最新在前

async def test_warranty_and_return_progress_mock():
    ...
    assert data["in_warranty"] in (True, False) and data["warranty_until"]
    assert progress["stage"] in ("待寄回", "已寄回", "质检中", "退款中", "已完成")
    assert unknown["error"] == "order_not_found"
```

- [ ] **Step 3: 跑测试确认失败** — FAIL。
- [ ] **Step 4: 实现两 Server** — 售后 mock 数据按 order_id 稳定生成(非随机关键字段,演示可复现)。
- [ ] **Step 5: 跑测试确认通过** — PASS。
- [ ] **Step 6: 起进程冒烟** — 两个终端各 `uv run python -m mcp_servers.logistics_server` / `..._after_sales_server`;`curl -s -X POST http://127.0.0.1:8765/mcp -H "Content-Type: application/json" -H "Accept: application/json, text/event-stream" -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"smoke","version":"0"}}}'` 返回 result。两个都起、都通后留一个终端跑着供后续任务。
- [ ] **Step 7: Commit** — `git commit -m "feat(ch08): 物流/售后 MCP Server"`

---

### Task 10: prompt 改造(建单规则 + 意图 few-shot + 工具清单口径)

**Files:**
- Modify: `app/graph/prompts.py`
- Modify: `app/prompts/chat.py`(旧母本同步,免两处口径漂移)
- Test: `tests/test_prompts.py`(追加断言);数据类验证:`evals/ch08_ticket_intent_cases.jsonl` + 真模型冒烟

**Interfaces:**
- Produces: `AGENT_BUSINESS_SYSTEM_PROMPT` / `AGENT_KNOWLEDGE_SYSTEM_PROMPT` / `AGENT_AFTER_SALES_SYSTEM_PROMPT` 含建单规则;`INTENT_SYSTEM_PROMPT` few-shot 含工单三条(→ 订单);业务 prompt 的「先调 query_logistics」改为「以本轮挂载的工具清单为准(物流轨迹工具名即 query_logistics)」。

- [ ] **Step 1: 写失败测试** — `tests/test_prompts.py` 追加:

```python
def test_all_agent_prompts_have_ticket_rule():
    for p in (AGENT_BUSINESS_SYSTEM_PROMPT, AGENT_KNOWLEDGE_SYSTEM_PROMPT,
              AGENT_AFTER_SALES_SYSTEM_PROMPT):
        assert "create_ticket" in p and "明确要求" in p and "追问" in p

def test_intent_prompt_routes_ticket_requests_to_order():
    assert "帮我建个工单" in INTENT_SYSTEM_PROMPT
    assert INTENT_SYSTEM_PROMPT.count("→ 订单") >= 2   # 工单 few-shot 落订单类

def test_business_prompt_no_hardcoded_tool_name_policy():
    assert "以本轮挂载的工具清单为准" in AGENT_BUSINESS_SYSTEM_PROMPT
```

- [ ] **Step 2: 跑测试确认失败** — FAIL。
- [ ] **Step 3: 改 prompt** — 三条 Agent prompt 各加一条规则(「仅客户明确要求建工单时调 create_ticket;缺问题描述或工单类型先追问,绝不编造;若前端取消则如实告知未建单」);意图 prompt 的 Few-shot 段加三条;业务 prompt 第 1 条改写;`app/prompts/chat.py` 同步。
- [ ] **Step 4: 跑测试确认通过** — PASS。
- [ ] **Step 5: 评估集 + 真模型冒烟** — 新建 `evals/ch08_ticket_intent_cases.jsonl`(≥10 条:该落订单的工单请求 4 条、该落投诉 2 条、政策/物流/商品各 1、闲聊 1),写一个 20 行的 `evals/run_ch08_intent_eval.py`(仿 `run_ch06_eval.py` 调 `classify_intent` 节点),跑一遍记录准确率;不达标先调 few-shot 再跑,不降标准。
- [ ] **Step 6: 同步 `app/tools/__init__.py` 的 `business_tools` 口径** — 每轮 Toolkit 的 `business_tools` 来自注册表(`query_order`/`query_product` + MCP 工具),**不再含 `query_logistics` 内置原件**;`make_toolkit_builder` 里 MCP source 为 None(单测/无 MCP 形态)→ 只剩两件,`tests/test_app_assembly.py` 的断言从 `["query_order","query_product","query_logistics"]` 改为两件 + 注释说明「物流由 MCP 接管,断言见 MCP 用例」。
- [ ] **Step 7: Commit** — `git commit -m "feat(ch08): 建单规则与工单意图 few-shot"`

---

### Task 11: 主装配接线(生产形态)

**Files:**
- Modify: `app/main.py`
- Test: `tests/test_app_assembly.py`(追加)

**Interfaces:**
- Produces: 生产形态(`engine is not None`)构造 `AppPluginRuntime(settings, session_factory)`、`MCPToolSource(settings)`、`ToolAuditRepo(session_factory)`,喂给 `make_toolkit_builder` 与 `GraphChatService(graph, store, settings, toolkit_builder, audit_repo=...)`;InMemory 单测形态保持空 Toolkit。
- Consumes: Task 6/8。

- [ ] **Step 1: 写失败测试** — `tests/test_app_assembly.py` 追加:生产形态装配后 `app.state` 暴露 `plugin_runtime` / `mcp_source`(诊断用);`make_toolkit_builder` 收到 mcp_source 参数。
- [ ] **Step 2: 跑测试确认失败** — FAIL。
- [ ] **Step 3: 实现** — `main.py` 装配段按 Interface 接线;`create_app` 签名加可选 `mcp_source: MCPToolSource | None = None`(测试可注入 fake)。
- [ ] **Step 4: 全量单测** — `uv run pytest tests/ -m "not integration" -v` → PASS。
- [ ] **Step 5: Commit** — `git commit -m "feat(ch08): 生产装配接入插件运行时/MCP/审计"`

---

### Task 12: 前端工单预览卡片(Vibe Coding)

**Files:**
- Modify: `app/static/index.html`(样式 + 渲染逻辑)

**Interfaces:**
- Consumes: SSE 帧 `{"type": "ticket_preview", "conversation_id", "ticket_type", "description"}`。
- Produces: 暂停气泡内预览卡,确认 → `resume: {"confirmed": true}`,取消 → `resume: {"confirmed": false}`。

- [ ] **Step 1: 加样式** — 复用 `.order-list` 卡片视觉变量,新增 `.ticket-preview` 块(类型徽标 + 描述正文 + 两按钮)。
- [ ] **Step 2: 加渲染分支** — `streamTurn` 的 SSE 分支追加 `ev.type === "ticket_preview"`:`mountTicketPreview(ai, ev)`;挂卡后置 `pausedAi = ai`、`ai.paused = true`(与订单卡片同款收尾分流)。
- [ ] **Step 3: 确认/取消** — 两按钮各自 `postResume({confirmed: true/false})`,沿用 `pickOrder` 的清空气泡 + `streamTurn(ai, body)` 结构;按钮置灰,取消后系统提示条「已取消建单」。
- [ ] **Step 4: 手工验收** — 起服务,走验收 4/5 两条对话,确认卡片出现、确认落库、取消不落库;订单卡片回归一次(ch06 路不回归即失败)。
- [ ] **Step 5: Commit** — `git commit -m "feat(ch08): 前端工单预览卡片"`

---

### Task 13: 演示脚本 + README + 全量验收

**Files:**
- Create: `scripts/ch08_demo_audit.py`
- Create: `app/tools/plugins/echo_demo.py`(验收 1 的演示工具,亦作示例插件)
- Modify: `README.md`(ch08 段:启动命令、验收步骤、审计查询 SQL)
- Modify: `dev-notes/ch08.md`(逐阶段追记在此任务收尾时补 finish 前各段——**注意:每任务完成时已随手追记,此处只补最后一段**)

**Interfaces:**
- Produces:
  - `echo_demo`:一个只读演示工具(`echo(text: str) -> str`),演示「新增一个文件即可用」。
  - `scripts/ch08_demo_audit.py`:注册两个假工具(`slow_read` 永远超时、`slow_write` 写且超时),用真 `ToolRegistry` + 真 `ToolAuditRepo` 跑,打印两条审计行;退出码 0。

- [ ] **Step 1: 写 echo_demo 插件** — `build(ctx)` 返回一个 `ToolSpec.make(echo)`;`echo` 用 `@tool` 定义,description 说明「回显文本,演示用」。重启服务后对 Agent 说「用 echo 工具回显 hello」验证可用(验收 1)。
- [ ] **Step 2: 写审计演示脚本** — 结构:

```python
# scripts/ch08_demo_audit.py
# 用法: PYTHONIOENCODING=utf-8 uv run python scripts/ch08_demo_audit.py
# 前置: docker compose up -d && docker exec -i cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service < sql/ch08.sql
# 期望输出(节选):
#   slow_read  status=超时      retry_count=2 duration_ms≈300
#   slow_write status=超时      retry_count=0 duration_ms≈100
```

- [ ] **Step 3: 跑演示脚本** — 断言输出两行、`retry_count` 分别为 2 与 0(验收 6)。
- [ ] **Step 4: 跑全量测试** — `uv run pytest tests/ -v`(含 integration,MySQL 必起)→ 全 PASS;记录条数。
- [ ] **Step 5: 六条验收逐条走** — 验收 1(echo)/2(物流 MCP)/3(Server 加工具只重启 Server)/4(建单确认)/5(取消审计)/6(演示脚本),每条把命令与预期写进 README ch08 段;验收 3 的「加工具」= 在 `after_sales_server.py` 加一个 `query_invoice(order_id)` 工具,重启该 Server,再问「1001 的发票开了吗」,Agent 用上(客服服务不重启)。
- [ ] **Step 6: Commit** — `git commit -m "feat(ch08): 演示工具、审计脚本与 README 验收文档"`

---

## 执行注意

- 每个任务完成时**立刻**向 `dev-notes/ch08.md` 追记一段(四样:关键原话 / 关键产出 / 拒绝或纠偏 / 翻车与返工),不许收尾一次性补。
- 任务 6 的 async 改造是机械面最大的一处:用 `grep -rn "toolkit_builder("` 找出全部调用点,改完跑全量单测,不留半同步半异步。
- 任务 9 的 SDK 为 mcp 1.30 的 `FastMCP`(依赖勘误见头部):`FastMCP("logistics", port=8765)` + `mcp.run(transport="streamable-http")`,port 不进 run。**不换库、不改传输**。
