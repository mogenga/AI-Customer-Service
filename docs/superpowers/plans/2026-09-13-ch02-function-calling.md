# ch02 Function Calling 工具链 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 给现有 SSE 客服聊天装上单轮 Function Calling:LangChain `@tool` 五个业务工具 + 工具基础设施(注册/校验/超时/重试)+ MySQL(Docker 3307)持久化,聊天记录含工具调用全量落库。

**Architecture:** 手写单轮编排——第一次 `bind_tools` 流式攒 chunk,有 tool_calls 则经 ToolRegistry 执行(错误兜底永不抛出)后回灌,第二次调用不绑工具物理收敛;SessionStore 协议 async 化,MysqlSessionStore 做 DB 唯一事实源;消息 ↔ messages 表双向映射(纯函数);SSE 增量 tool 状态帧。

**Tech Stack:** FastAPI + SQLAlchemy 2.0 async(asyncmy,降级 aiomysql)+ MySQL 8.4(Docker 3307:3306)+ LangChain 1.x(`langchain_core.tools.tool` + `bind_tools`)+ pytest(TDD)+ 真 MySQL 集成测试。

**依据 spec:** `docs/superpowers/specs/2026-09-12-ch02-function-calling-design.md`(已评审定稿)

**执行约定:**
- 工作分支:`ch02-function-calling`(worktree),完结后合并 main 并清理(沿用 ch01 惯例)
- 每个任务收尾:dev-notes/ch02.md 追记一行 + 一次 commit(信息用 `feat:`/`test:`/`chore:` 等常规前缀)
- 集成测试标 `pytest.mark.integration`,MySQL(3307)连不上自动 skip;跑前先 `docker compose up -d`
- 聊天页(app/static/index.html)是 Vibe Coding 例外(T14),不套 TDD/评审流程
- 命令一律在 worktree 根目录跑;Python 用 `uv run`

---

## 文件结构(全景)

```
docker-compose.yml                       # 新增:MySQL 8.4,3307:3306,initdb 挂 sql/ch02.sql
sql/ch02.sql                             # 修改:文件尾补 faq INSERT 测试数据段
app/
  core/config.py                         # 修改:+ DB 五项配置、db_driver、工具超时/重试配置、db_url 属性
  db/engine.py                           # 新增:create_async_engine + async_sessionmaker
  db/models.py                           # 新增:四 ORM,严格对齐 sql/ch02.sql DDL
  repositories/
    messages.py                          # 新增:MessageRepo + rows↔LangChain 消息双向映射(纯函数,TDD)
    conversations.py                     # 新增:ConversationRepo(get_or_create / set_status)
    faqs.py                              # 新增:FaqRepo.search_like(LIKE 检索,转义 %/_)
    tickets.py                           # 新增:TicketRepo.create(工单号 = T+日期+当日序号,冲突重试)
  services/
    session_store.py                     # 修改:协议 async 化(+get_or_create);InMemory 跟改
    session_store_mysql.py               # 新增:MysqlSessionStore(DB 唯一事实源)
    trimmer.py                           # 修改:assistant(tool_calls)+ToolMessage 成组裁剪,保底组感知
    chat_service.py                      # 修改:单轮工具编排(§5 数据流)
    extraction_service.py                # 不动
  tools/
    __init__.py                          # 新增:build_tools(session_factory, conversation_id)
    registry.py                          # 新增:ToolRegistry(execute 永不抛出,校验/超时/重试/兜底)
    ecommerce.py                         # 新增:query_order / query_product / query_logistics(mock)
    mock_data.py                         # 新增:三个 mock 数据生成器
    knowledge.py                         # 新增:make_query_faq 工厂(LIKE 查 faq)
    ticketing.py                         # 新增:make_create_ticket 工厂(建单+会话置已转人工)
  prompts/chat.py                        # 修改:system prompt 改工具规则;删 build_chat_prompt
  api/routes_chat.py                     # 修改:+user_id 入参;cid 来自 ensure_conversation;tool 帧透传
  main.py                                # 修改:DB 装配 + lifespan ping fail-fast + 默认工具集
  static/index.html                      # 修改(T14 Vibe Coding):user_id、工具徽章、chips
evals/
  run_tool_eval.py                       # 新增:3 条标注问法真模型评估脚本
tests/
  conftest.py                            # 新增:integration 基座(MySQL 探活 + session_factory fixture)
  fakes.py                               # 修改:ScriptedChatModel 支持整条 AIMessage 脚本(含 tool_calls)
  test_message_codec.py                  # 新增
  test_trimmer.py                        # 修改:+组感知用例
  test_session_store.py                  # 修改:InMemory async 化 + get_or_create 用例
  test_repositories.py                   # 新增(integration)
  test_session_store_mysql.py            # 新增(integration)
  test_tools_mock.py                     # 新增
  test_tool_registry.py                  # 新增
  test_chat_service.py                   # 修改:async 适配
  test_chat_service_tools.py             # 新增:编排核心用例
  test_chat_api.py                       # 修改:user_id / tool 帧用例
  test_prompts.py                        # 修改:常量断言
pyproject.toml                           # 修改:+sqlalchemy/asyncmy 依赖、integration marker
.env.example                             # 修改:+DB 配置段
```

---

### Task 1: 依赖与配置基建(含 ORM 与 engine 骨架)

**Files:**
- Modify: `pyproject.toml`
- Modify: `app/core/config.py`
- Create: `app/db/engine.py`
- Create: `app/db/models.py`
- Modify: `.env.example`
- Modify: `tests/test_config.py`
- Create: `docker-compose.yml`(本任务先建文件,T2 起库)

- [ ] **Step 1: 装依赖**

```bash
uv add "sqlalchemy>=2.0" "asyncmy>=0.2.9"
```

若 asyncmy 在本机装不上(无预编译轮子),降级:`uv remove asyncmy && uv add aiomysql`,后续 db_url 用 `db_driver` 配置字段切换,不改代码。

- [ ] **Step 2: 写失败的配置测试(tests/test_config.py 追加)**

```python
def test_db_url_defaults():
    s = Settings(llm_base_url="http://x", llm_api_key="k", llm_model="m")
    assert s.db_host == "127.0.0.1"
    assert s.db_port == 3307
    assert s.db_name == "ai_customer_service"
    assert s.db_url.render_as_string(hide_password=False) == "mysql+asyncmy://root:cs_root_2026@127.0.0.1:3307/ai_customer_service?charset=utf8mb4"

def test_db_url_driver_fallback():
    s = Settings(llm_base_url="http://x", llm_api_key="k", llm_model="m", db_driver="aiomysql", db_password="p")
    assert s.db_url.render_as_string(hide_password=False).startswith("mysql+aiomysql://root:p@")
```

- [ ] **Step 3: 跑测试确认失败**

Run: `uv run pytest tests/test_config.py -x -q`
Expected: FAIL(无 db_* 字段)

- [ ] **Step 4: 实现 config 扩展**

`app/core/config.py` 的 `Settings` 追加字段与属性:

```python
    # ── ch02:数据库与工具 ──
    db_host: str = "127.0.0.1"
    db_port: int = 3307          # 3306 被本机 MySQL 服务占用,Docker 映射 3307
    db_user: str = "root"
    db_password: str = "cs_root_2026"
    db_name: str = "ai_customer_service"
    db_driver: str = "asyncmy"   # asyncmy 装不上时 .env 改 aiomysql,代码不动
    tool_timeout_seconds: float = 5.0
    tool_max_retries: int = 2
    tool_retry_delay_seconds: float = 0.3

    @property
    def db_url(self) -> URL:
        # URL.create 而非字符串拼接:密码含 @ / : 等特殊字符时不会被截断错位
        return URL.create(
            drivername=f"mysql+{self.db_driver}",
            username=self.db_user,
            password=self.db_password,
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
            query={"charset": "utf8mb4"},
        )
```

- [ ] **Step 5: 跑测试确认通过**

Run: `uv run pytest tests/test_config.py -q`
Expected: PASS(全绿,含 ch01 旧用例)

- [ ] **Step 6: ORM 与 engine**

`app/db/models.py`(严格对齐 sql/ch02.sql,列名/枚举值一个不差):

```python
# app/db/models.py
"""四个 ORM,严格对齐 sql/ch02.sql 的 DDL;改表先改 DDL 再改这里。"""
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, Text, func
from sqlalchemy.dialects.mysql import BIGINT, ENUM, JSON
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class ConversationORM(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(ENUM("进行中", "已转人工", "已结束"), default="进行中")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())


class MessageORM(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        BIGINT(unsigned=True), ForeignKey("conversations.id"), index=True
    )
    role: Mapped[str] = mapped_column(ENUM("user", "assistant", "tool"))
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    tool_calls: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [{id,name,args}]
    tool_call_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class FaqORM(Base):
    __tablename__ = "faq"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    question: Mapped[str] = mapped_column(String(512))
    answer: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())


class TicketORM(Base):
    __tablename__ = "tickets"

    ticket_no: Mapped[str] = mapped_column(String(32), primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        BIGINT(unsigned=True), ForeignKey("conversations.id"), index=True
    )
    description: Mapped[str] = mapped_column(Text)
    ticket_type: Mapped[str] = mapped_column(ENUM("售后", "投诉", "咨询"))
    status: Mapped[str] = mapped_column(ENUM("待处理", "已处理"), default="待处理")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
```

`app/db/engine.py`:

```python
# app/db/engine.py
"""异步引擎与会话工厂。URL 组装见 Settings.db_url;池化随进程生命周期,不手动 dispose(除测试)。"""
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings


def create_db_engine(settings: Settings):
    return create_async_engine(settings.db_url, pool_pre_ping=True, pool_recycle=3600)


def create_session_factory(engine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)
```

冒烟:`uv run python -c "from app.db.models import ConversationORM, MessageORM, FaqORM, TicketORM; from app.db.engine import create_db_engine; print('ok')"`
Expected: `ok`

- [ ] **Step 7: docker-compose.yml 与 .env.example**

`docker-compose.yml`:

```yaml
services:
  mysql:
    image: mysql:8.4
    container_name: cs-ch02-mysql
    ports:
      - "3307:3306"          # 3306 被本机 MySQL 服务占用
    environment:
      MYSQL_ROOT_PASSWORD: cs_root_2026
      MYSQL_DATABASE: ai_customer_service
    volumes:
      - ./sql/ch02.sql:/docker-entrypoint-initdb.d/01-ch02.sql:ro
      - cs_mysql_data:/var/lib/mysql
    healthcheck:
      test: ["CMD", "mysqladmin", "ping", "-h", "127.0.0.1", "-pcs_root_2026"]
      interval: 3s
      timeout: 3s
      retries: 20

volumes:
  cs_mysql_data:
```

`.env.example` 追加(并同步写进本地 `.env`):

```
# ── ch02:数据库(Docker MySQL,宿主机端口 3307)──
DB_HOST=127.0.0.1
DB_PORT=3307
DB_USER=root
DB_PASSWORD=cs_root_2026
DB_NAME=ai_customer_service
# DB_DRIVER=aiomysql   # asyncmy 装不上时的降级驱动
```

- [ ] **Step 8: Commit**

```bash
git add -A && git commit -m "feat: ch02 基建——SQLAlchemy async 依赖/DB 配置/四 ORM/engine/docker-compose"
```

---

### Task 2: 起 MySQL 集成基座(conftest)

**Files:**
- Create: `tests/conftest.py`
- Modify: `pyproject.toml`(markers)

- [ ] **Step 1: 注册 integration marker(pyproject.toml)**

```toml
[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
markers = ["integration: 需要真 MySQL(docker compose up -d),连不上自动 skip"]
```

- [ ] **Step 2: 写 tests/conftest.py**

```python
# tests/conftest.py
"""集成测试基座:MySQL 探活 + 每测试独立的 engine/session_factory(同事件循环内建毁)。"""
import socket

import pytest


def mysql_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 3307), timeout=0.5):
            return True
    except OSError:
        return False


@pytest.fixture
async def session_factory():
    """函数级 fixture:引擎与测试同循环创建/销毁,避免跨循环连接复用问题。"""
    if not mysql_up():
        pytest.skip("MySQL(127.0.0.1:3307)未启动:先 docker compose up -d")
    from app.core.config import get_settings
    from app.db.engine import create_db_engine, create_session_factory

    engine = create_db_engine(get_settings())
    factory = create_session_factory(engine)
    yield factory
    await engine.dispose()
```

- [ ] **Step 3: 起库并验证 DDL 生效**

```bash
docker compose up -d
docker compose exec mysql mysql -uroot -pcs_root_2026 -e "USE ai_customer_service; SHOW TABLES;"
```

Expected: 四张表 `conversations / faq / messages / tickets`。注意:若之前起过旧数据卷,`docker compose down -v` 重建(initdb 脚本只在首建执行)。

- [ ] **Step 4: Commit**

```bash
git add -A && git commit -m "chore: 集成测试基座与 integration marker;Docker MySQL 起库验证"
```

---

### Task 3: 消息序列化映射(纯函数,TDD)

**Files:**
- Create: `app/repositories/messages.py`(本任务只放两个纯函数)
- Create: `tests/test_message_codec.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_message_codec.py
"""消息 ↔ messages 表行 双向映射:四类消息 round-trip 等价。"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.db.models import MessageORM
from app.repositories.messages import messages_to_rows, rows_to_messages


def _row(role, content=None, tool_calls=None, tool_call_id=None):
    return MessageORM(conversation_id=1, role=role, content=content,
                      tool_calls=tool_calls, tool_call_id=tool_call_id)


def test_human_round_trip():
    msgs = [HumanMessage(content="你好")]
    assert rows_to_messages(messages_to_rows(1, msgs)) == msgs


def test_plain_ai_round_trip():
    msgs = [AIMessage(content="您好,有什么可以帮您?")]
    assert rows_to_messages(messages_to_rows(1, msgs)) == msgs


def test_ai_with_tool_calls_round_trip():
    msgs = [AIMessage(content="", tool_calls=[{"id": "call_1", "name": "query_order", "args": {"order_id": "1001"}}])]
    rows = messages_to_rows(1, msgs)
    assert rows[0].role == "assistant"
    assert rows[0].content is None            # 纯工具申请,content 落 NULL
    assert rows[0].tool_calls == [{"id": "call_1", "name": "query_order", "args": {"order_id": "1001"}}]
    assert rows_to_messages(rows) == msgs


def test_tool_message_round_trip():
    msgs = [ToolMessage(content='{"status": "运输中"}', tool_call_id="call_1")]
    rows = messages_to_rows(1, msgs)
    assert rows[0].role == "tool" and rows[0].tool_call_id == "call_1"
    assert rows_to_messages(rows) == msgs


def test_full_turn_round_trip():
    msgs = [
        HumanMessage(content="订单 1001 到哪了"),
        AIMessage(content="", tool_calls=[{"id": "call_9", "name": "query_logistics", "args": {"order_id": "1001"}}]),
        ToolMessage(content='{"carrier": "顺丰"}', tool_call_id="call_9"),
        AIMessage(content="您的订单已发货"),
    ]
    assert rows_to_messages(messages_to_rows(7, msgs)) == msgs
    assert all(r.conversation_id == 7 for r in messages_to_rows(7, msgs))


def test_system_message_rejected():
    with pytest.raises(ValueError):
        messages_to_rows(1, [SystemMessage(content="sys")])


def test_row_to_message_accepts_json_str_tool_calls():
    # 防御:驱动若返回字符串形式 JSON 也能解析
    row = _row("assistant", None, tool_calls='[{"id": "c1", "name": "t", "args": {}}]')
    msg = rows_to_messages([row])[0]
    # 过滤 "type":langchain-core 构造 AIMessage 时会给 tool_calls 规范化补 type 键,非映射契约,
    # 断言只约束契约内的三元组(id/name/args),比写死库内部形态更抗版本变化。
    assert [{k: v for k, v in tc.items() if k != "type"} for tc in msg.tool_calls] == [{"id": "c1", "name": "t", "args": {}}]
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_message_codec.py -q`
Expected: FAIL(ModuleNotFoundError: app.repositories)

- [ ] **Step 3: 实现纯函数(app/repositories/messages.py,暂不放 Repo 类)**

```python
# app/repositories/messages.py
"""messages 表数据访问 + LangChain 消息 ↔ 行 双向映射(映射为纯函数,无 DB 依赖可单测)。"""
import json
from collections.abc import Iterable, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from app.db.models import MessageORM

__all__ = ["messages_to_rows", "rows_to_messages", "MessageRepo"]  # MessageRepo 在后续任务补


def _parse_tool_calls(raw) -> list[dict]:
    calls = json.loads(raw) if isinstance(raw, str) else raw
    return [{"id": c["id"], "name": c["name"], "args": c.get("args") or {}} for c in calls]


def rows_to_messages(rows: Iterable[MessageORM]) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    for r in rows:
        if r.role == "user":
            out.append(HumanMessage(content=r.content or ""))
        elif r.role == "assistant":
            if r.tool_calls:
                out.append(AIMessage(content=r.content or "", tool_calls=_parse_tool_calls(r.tool_calls)))
            else:
                out.append(AIMessage(content=r.content or ""))
        elif r.role == "tool":
            out.append(ToolMessage(content=r.content or "", tool_call_id=r.tool_call_id or ""))
        else:
            raise ValueError(f"未知消息 role: {r.role}")
    return out


def messages_to_rows(conversation_id: int, messages: Sequence[BaseMessage]) -> list[MessageORM]:
    rows: list[MessageORM] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            rows.append(MessageORM(conversation_id=conversation_id, role="user", content=m.text))
        elif isinstance(m, ToolMessage):
            rows.append(MessageORM(conversation_id=conversation_id, role="tool",
                                   content=m.text, tool_call_id=m.tool_call_id))
        elif isinstance(m, AIMessage):
            if m.tool_calls:
                rows.append(MessageORM(
                    conversation_id=conversation_id, role="assistant",
                    content=m.text or None,     # 纯工具申请正文为空 → NULL
                    tool_calls=[{"id": tc["id"], "name": tc["name"], "args": tc["args"]} for tc in m.tool_calls],
                ))
            else:
                rows.append(MessageORM(conversation_id=conversation_id, role="assistant", content=m.text))
        else:
            raise ValueError(f"不支持持久化的消息类型: {type(m).__name__}")
    return rows
```

(先删掉 `__all__` 里的 MessageRepo 或注释掉,Task 6 再加。)

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_message_codec.py -q`
Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: 消息序列化映射纯函数(四类消息 round-trip,TDD)"
```

---

### Task 4: trimmer 组感知裁剪(TDD)

**Files:**
- Modify: `app/services/trimmer.py`
- Modify: `tests/test_trimmer.py`(追加用例,不删旧用例)

- [ ] **Step 1: 追加失败测试(tests/test_trimmer.py)**

```python
# ── ch02:组感知 ──
from langchain_core.messages import AIMessage, ToolMessage

def _huge(n=200):
    return HumanMessage(content="字" * n)

def test_tool_group_kept_whole_when_budget_tight():
    group = [AIMessage(content="", tool_calls=[{"id": "c1", "name": "t", "args": {}}]),
             ToolMessage(content="结果", tool_call_id="c1")]
    msgs = [_huge(), group[0], group[1]]
    out = trim_history(msgs, budget_tokens=10, counter=counter)
    # 组不可拆:要么全在,要么全不在——这里保底兜住最新组
    assert group[0] in out and group[1] in out

def test_tool_group_dropped_whole_when_out_of_budget():
    group = [AIMessage(content="", tool_calls=[{"id": "c1", "name": "t", "args": {}}]),
             ToolMessage(content="结果", tool_call_id="c1")]
    msgs = [group[0], group[1], _huge(), HumanMessage("最新1"), AIMessage("最新2"), HumanMessage("最新3")]
    out = trim_history(msgs, budget_tokens=10, counter=counter)
    assert group[0] not in out and group[1] not in out   # 整组丢,不留孤儿 ToolMessage

def test_floor_is_group_aware():
    # 保底口径 = 最新 2 条消息,但按组扩展:最新 2 条里含某组的成员 → 整组保留
    group = [AIMessage(content="", tool_calls=[{"id": "c1", "name": "t", "args": {}}]),
             ToolMessage(content="结果", tool_call_id="c1")]
    msgs = [_huge(), _huge(), *group]
    out = trim_history(msgs, budget_tokens=0, counter=counter)
    assert out == group   # 预算 0:最新 2 条消息正是这一组,整组保住,更旧的丢弃
```

(`counter` 是本文件已有的字数计数器。保底语义与 ch01 的差别仅在组跨界时连带配对消息——纯文本序列行为不变。)

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_trimmer.py -q`
Expected: 新增 3 条 FAIL(现实现会把组裁散)

- [ ] **Step 3: 实现组感知(app/services/trimmer.py 重写核心循环)**

保底语义变化:保底仍按「最新 2 条**消息**」计,但从消息粒度改为**按单元整组保留**——单元 = 单条消息,或 assistant(tool_calls)+ 其后全部 ToolMessage 成组;保底区内碰到组的成员就连带整组。纯文本消息序列下行为与 ch01 完全一致。

```python
FLOOR_KEEP = 2  # 保底保留的最新「消息」条数(按组扩展,见 _group_units)


def _group_units(messages: list[BaseMessage]) -> list[list[BaseMessage]]:
    """assistant(tool_calls) 与其后紧邻的 ToolMessage 成一个不可拆单元,防裁出孤儿 ToolMessage。"""
    units: list[list[BaseMessage]] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if isinstance(m, AIMessage) and m.tool_calls:
            group = [m]
            i += 1
            while i < len(messages) and isinstance(messages[i], ToolMessage):
                group.append(messages[i])
                i += 1
            units.append(group)
        else:
            units.append([m])
            i += 1
    return units


def trim_history(messages, budget_tokens, counter=None):
    count = counter if counter is not None else _default_counter()
    system = [m for m in messages if isinstance(m, SystemMessage)]
    rest = [m for m in messages if not isinstance(m, SystemMessage)]
    if not rest:
        return list(system)

    kept_units: list[list[BaseMessage]] = []
    total = 0
    floor_msgs = 0          # 已保底的消息条数(整组一起计)
    for unit in reversed(_group_units(rest)):
        cost = sum(count(m.text if isinstance(m.text, str) else str(m.text)) for m in unit)
        if floor_msgs >= FLOOR_KEEP and total + cost > budget_tokens:
            break
        kept_units.append(unit)
        total += cost
        floor_msgs += len(unit)
    kept_units.reverse()    # 只反单元序,不反组内顺序(组内 ToolMessage 必须跟在配对 AIMessage 之后)
    return system + [m for unit in kept_units for m in unit]
```

(文件头 docstring 同步更新保底口径;`AIMessage`/`ToolMessage` 补 import。)

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_trimmer.py -q`
Expected: 全绿(ch01 旧用例 + 新用例)

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: trimmer 组感知裁剪——tool_calls 成组不可拆,保底按最新2条消息组扩展"
```

---

### Task 5: SessionStore 协议 async 化 + 现有链路适配

**Files:**
- Modify: `app/services/session_store.py`
- Modify: `app/services/chat_service.py`(最小适配:await store)
- Modify: `app/api/routes_chat.py`(cid 改由 ensure_conversation 出)
- Modify: `tests/test_session_store.py`、`tests/test_chat_service.py`、`tests/test_chat_api.py`

本任务只做 async 化平移,不引入工具——收口后 ch01 行为不变、全绿。工具编排是 Task 10。

- [ ] **Step 1: 改协议与 InMemory(app/services/session_store.py)**

```python
@runtime_checkable
class SessionStore(Protocol):
    async def get_or_create(self, cid_hint: str | None, user_id: str) -> str: ...
    async def get_history(self, conversation_id: str) -> list[BaseMessage]: ...
    async def append(self, conversation_id: str, messages: Sequence[BaseMessage]) -> None: ...
    async def exists(self, conversation_id: str) -> bool: ...


class InMemorySessionStore:
    """单测用。cid 语义与 ch01 一致:给了 hint 就沿用(哪怕没见过),None 才生成新 id。"""

    def __init__(self) -> None:
        self._data: dict[str, list[BaseMessage]] = {}
        self._users: dict[str, str] = {}
        self._lock = threading.Lock()

    async def get_or_create(self, cid_hint: str | None, user_id: str) -> str:
        with self._lock:
            cid = cid_hint if cid_hint else f"c-{uuid.uuid4().hex[:12]}"
            self._data.setdefault(cid, [])
            self._users[cid] = user_id
            return cid

    async def get_history(self, conversation_id: str) -> list[BaseMessage]:
        with self._lock:
            return list(self._data.get(conversation_id, []))

    async def append(self, conversation_id: str, messages: Sequence[BaseMessage]) -> None:
        with self._lock:
            self._data.setdefault(conversation_id, []).extend(messages)

    async def exists(self, conversation_id: str) -> bool:
        with self._lock:
            return conversation_id in self._data
```

(import 补 uuid;删除原 `new id` 相关逻辑。)

- [ ] **Step 2: 改 ChatService 签名与 await(app/services/chat_service.py)**

```python
    async def ensure_conversation(self, cid_hint: str | None, user_id: str) -> str:
        return await self.store.get_or_create(cid_hint, user_id)

    async def stream_reply(self, conversation_id: str, message: str) -> AsyncIterator[dict[str, Any]]:
        history = await self.store.get_history(conversation_id)
        # …中段逻辑不变,finally 改为:
        finally:
            msgs: list[BaseMessage] = [HumanMessage(content=message)]
            if parts:
                msgs.append(AIMessage(content="".join(parts)))
            await self.store.append(conversation_id, msgs)
```

- [ ] **Step 3: 改路由 cid 产生方式(app/api/routes_chat.py)**

删除 `new_conversation_id` 与 `import uuid`;`chat()` 开头改为:

```python
        try:
            cid = await chat_service.ensure_conversation(req.conversation_id, "guest")
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"会话存储不可用:{exc}") from exc
```

(user_id 入参在 Task 11 加,这里先固定 "guest" 保持行为不变。)

- [ ] **Step 4: 更新受影响测试并全绿**

- `tests/test_session_store.py`:方法调用前加 `await`;新增用例——`get_or_create(None, "u")` 返回 c- 前缀新 id;`get_or_create("c-abc", "u")` 原样返回;同 cid 的 user_id 覆盖更新
- `tests/test_chat_service.py`:`stream_reply` 调用改 `async for`(原本就是 async for 的不用动);构造 store 无需变。注意 `test_two_rounds_share_history_via_service` 里对 `store.get_history(...)` 的两处同步断言调用要补 `await`
- `tests/test_chat_api.py`:POST 请求仍不带 conversation_id → 断言 meta.conversation_id 以 "c-" 开头(InMemory 生成)

Run: `uv run pytest -q`
Expected: 全部通过(含 ch01 全部旧用例)

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "refactor: SessionStore 协议 async 化(+get_or_create),InMemory/链路适配,行为不变"
```

---

### Task 6: 四个仓库(集成测试,TDD)

**Files:**
- Modify: `app/repositories/messages.py`(补 MessageRepo)
- Create: `app/repositories/conversations.py`
- Create: `app/repositories/faqs.py`
- Create: `app/repositories/tickets.py`
- Create: `tests/test_repositories.py`(integration)
- Create: `app/repositories/__init__.py`、按需补各 `__init__.py`

- [ ] **Step 1: 写失败集成测试**

```python
# tests/test_repositories.py
"""仓库层集成测试:真 MySQL。先 docker compose up -d。"""
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from sqlalchemy import select

pytestmark = pytest.mark.integration

from app.db.models import ConversationORM
from app.repositories.conversations import ConversationRepo
from app.repositories.faqs import FaqRepo
from app.repositories.messages import MessageRepo
from app.repositories.tickets import TicketRepo


async def test_conversation_get_or_create_idempotent(session_factory):
    async with session_factory() as session:
        repo = ConversationRepo(session)
        cid1 = await repo.get_or_create(None, f"u-{uuid.uuid4().hex[:6]}")
        cid2 = await repo.get_or_create(str(cid1), "anyone")
        assert cid1 == cid2                      # 已存在 → 原样返回
        assert await repo.get_or_create("not-a-number", "u") != cid1


async def test_conversation_set_status(session_factory):
    async with session_factory() as session:
        repo = ConversationRepo(session)
        cid = await repo.get_or_create(None, "u-status")
        await repo.set_status(cid, "已转人工")
        row = await session.get(ConversationORM, cid)
        assert row.status == "已转人工"


async def test_message_append_and_history_with_tools(session_factory):
    async with session_factory() as session:
        cid = await ConversationRepo(session).get_or_create(None, "u-msg")
        msgs = [
            HumanMessage(content="订单 1001 到哪了"),
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "query_logistics", "args": {"order_id": "1001"}}]),
            ToolMessage(content='{"carrier": "顺丰"}', tool_call_id="c1"),
            AIMessage(content="已发货"),
        ]
        await MessageRepo(session).append(cid, msgs)
        history = await MessageRepo(session).get_history(cid)
        assert history == msgs


async def test_faq_search_like_hits_and_escapes(session_factory):
    async with session_factory() as session:
        repo = FaqRepo(session)
        hits = await repo.search_like("退货")
        assert len(hits) >= 1 and "退" in hits[0].question
        assert await repo.search_like("") == []
        # 转义:把 % 当字面量查,不该全表命中
        assert len(await repo.search_like("%%")) <= 3


async def test_faq_yunfei_deliberately_misses(session_factory):
    """验收 3:测试数据刻意不含「邮费/运费」,LIKE 必须 0 命中(漏召回是预期)。"""
    async with session_factory() as session:
        repo = FaqRepo(session)
        assert await repo.search_like("邮费") == []
        assert await repo.search_like("运费") == []


async def test_ticket_create_increments_daily_seq(session_factory):
    async with session_factory() as session:
        crepo = ConversationRepo(session)
        trepo = TicketRepo(session)
        cid = await crepo.get_or_create(None, "u-ticket")
        no1 = await trepo.create(cid, "测试工单一", "售后")
        no2 = await trepo.create(cid, "测试工单二", "投诉")
        import re
        assert re.fullmatch(r"T\d{8}\d{3}", no1)
        assert int(no2[-3:]) == int(no1[-3:]) + 1
        await crepo.set_status(cid, "已转人工")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_repositories.py -q`
Expected: FAIL(模块不存在)

- [ ] **Step 3: 实现四仓**

`app/repositories/conversations.py`:

```python
# app/repositories/conversations.py
from sqlalchemy import AsyncSession  # noqa: F401  (仅类型提示用,实际 from sqlalchemy.ext.asyncio)
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ConversationORM


class ConversationRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_or_create(self, cid_hint: str | None, user_id: str) -> int:
        """hint 可解析为数字且行存在 → 返回;否则新建。auto_increment 无法沿用任意 id。"""
        if cid_hint and cid_hint.isdigit():
            row = await self.session.get(ConversationORM, int(cid_hint))
            if row is not None:
                return row.id
        row = ConversationORM(user_id=user_id, status="进行中")
        self.session.add(row)
        await self.session.commit()
        await self.session.refresh(row)
        return row.id

    async def set_status(self, cid: int, status: str) -> None:
        row = await self.session.get(ConversationORM, cid)
        if row is None:
            raise ValueError(f"会话不存在: {cid}")
        row.status = status
        await self.session.commit()
```

(注:开头两行 import 只保留 `sqlalchemy.ext.asyncio` 一行,别抄重复。)

`app/repositories/messages.py` 追加:

```python
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession


class MessageRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def append(self, conversation_id: int, messages: Sequence[BaseMessage]) -> None:
        self.session.add_all(messages_to_rows(conversation_id, messages))
        await self.session.commit()

    async def get_history(self, conversation_id: int) -> list[BaseMessage]:
        result = await self.session.execute(
            select(MessageORM)
            .where(MessageORM.conversation_id == conversation_id)
            .order_by(MessageORM.id.asc())
        )
        return rows_to_messages(result.scalars().all())
```

`app/repositories/faqs.py`:

```python
# app/repositories/faqs.py
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import FaqORM


class FaqRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def search_like(self, keyword: str, limit: int = 3) -> list[FaqORM]:
        """SQL LIKE 关键词检索(question/answer);% _ \ 转义防通配注入。ch03 起改向量检索。"""
        kw = keyword.strip()
        if not kw:
            return []
        escaped = kw.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")
        pattern = f"%{escaped}%"
        stmt = (
            select(FaqORM)
            .where(or_(FaqORM.question.like(pattern, escape="\\"), FaqORM.answer.like(pattern, escape="\\")))
            .order_by(FaqORM.id.asc())
            .limit(limit)
        )
        return list((await self.session.execute(stmt)).scalars().all())
```

`app/repositories/tickets.py`:

```python
# app/repositories/tickets.py
from datetime import date

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import TicketORM


class TicketRepo:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, conversation_id: int, description: str, ticket_type: str) -> str:
        """工单号 = T + 日期 + 当日最大序号+1(三位补零);主键冲突整体重试一次。"""
        last_exc: Exception | None = None
        for _ in range(2):
            ticket_no = await self._next_ticket_no()
            try:
                self.session.add(TicketORM(
                    ticket_no=ticket_no, conversation_id=conversation_id,
                    description=description, ticket_type=ticket_type,
                ))
                await self.session.commit()
                return ticket_no
            except IntegrityError as exc:
                last_exc = exc
                await self.session.rollback()
        raise RuntimeError(f"工单号生成冲突,重试仍失败: {last_exc}")

    async def _next_ticket_no(self) -> str:
        prefix = f"T{date.today():%Y%m%d}"
        max_no = (await self.session.execute(
            select(func.max(TicketORM.ticket_no)).where(TicketORM.ticket_no.like(prefix + "%"))
        )).scalar()
        seq = int(max_no[len(prefix):]) + 1 if max_no else 1
        return f"{prefix}{seq:03d}"
```

补空 `app/repositories/__init__.py`。

- [ ] **Step 4: 跑集成测试确认通过(需 Task 2 的库已起)**

Run: `docker compose up -d && uv run pytest tests/test_repositories.py -q`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: 四仓(conversations/messages/faqs/tickets)+ 集成测试(含邮费漏召回断言)"
```

---

### Task 7: MysqlSessionStore(集成测试)

**Files:**
- Create: `app/services/session_store_mysql.py`
- Create: `tests/test_session_store_mysql.py`(integration)

- [ ] **Step 1: 写失败测试**

```python
# tests/test_session_store_mysql.py
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

pytestmark = pytest.mark.integration

from app.services.session_store import SessionStore
from app.services.session_store_mysql import MysqlSessionStore


async def test_implements_protocol(session_factory):
    assert isinstance(MysqlSessionStore(session_factory), SessionStore)


async def test_get_or_create_and_history_round_trip(session_factory):
    store = MysqlSessionStore(session_factory)
    user = f"u-{uuid.uuid4().hex[:6]}"
    cid = await store.get_or_create(None, user)
    assert cid.isdigit()
    assert await store.get_or_create(cid, user) == cid
    msgs = [
        HumanMessage(content="查物流"),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "query_logistics", "args": {"order_id": "1001"}}]),
        ToolMessage(content="{}", tool_call_id="c1"),
        AIMessage(content="顺丰已发货"),
    ]
    await store.append(cid, msgs)
    assert await store.get_history(cid) == msgs
    assert await store.exists(cid) is True


async def test_history_survives_new_engine(session_factory):
    """重启语义:换新 engine(模拟进程重启)后历史仍在——DB 是唯一事实源。"""
    from app.core.config import get_settings
    from app.db.engine import create_db_engine, create_session_factory

    store = MysqlSessionStore(session_factory)
    cid = await store.get_or_create(None, "u-restart")
    await store.append(cid, [HumanMessage(content="还在吗")])

    engine2 = create_db_engine(get_settings())
    store2 = MysqlSessionStore(create_session_factory(engine2))
    history = await store2.get_history(cid)
    await engine2.dispose()
    assert history == [HumanMessage(content="还在吗")]
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_session_store_mysql.py -q`
Expected: FAIL(模块不存在)

- [ ] **Step 3: 实现(app/services/session_store_mysql.py)**

```python
# app/services/session_store_mysql.py
"""DB 唯一事实源的会话存储:历史读写全走 conversations/messages 表。"""
from collections.abc import Sequence

from langchain_core.messages import BaseMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.conversations import ConversationRepo
from app.repositories.messages import MessageRepo


class MysqlSessionStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._sf = session_factory

    async def get_or_create(self, cid_hint: str | None, user_id: str) -> str:
        async with self._sf() as session:
            return str(await ConversationRepo(session).get_or_create(cid_hint, user_id))

    async def get_history(self, conversation_id: str) -> list[BaseMessage]:
        async with self._sf() as session:
            return await MessageRepo(session).get_history(int(conversation_id))

    async def append(self, conversation_id: str, messages: Sequence[BaseMessage]) -> None:
        async with self._sf() as session:
            await MessageRepo(session).append(int(conversation_id), messages)

    async def exists(self, conversation_id: str) -> bool:
        async with self._sf() as session:
            return conversation_id.isdigit() and await session.get(ConversationORM_ := __import__(
                "app.db.models", fromlist=["ConversationORM"]).ConversationORM, int(conversation_id)) is not None
```

(`exists` 别学上面这行偷懒写法,正常 import ConversationORM 后写直白版;此处示意逻辑。)

- [ ] **Step 4: 跑集成测试确认通过**

Run: `uv run pytest tests/test_session_store_mysql.py -q`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: MysqlSessionStore——DB 唯一事实源,含换引擎重启语义集成测试"
```

---

### Task 8: mock 三工具(TDD)

**Files:**
- Create: `app/tools/__init__.py`(暂时只含包标记,build_tools 在 Task 10 补)
- Create: `app/tools/mock_data.py`
- Create: `app/tools/ecommerce.py`
- Create: `tests/test_tools_mock.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_tools_mock.py
"""mock 工具:返回随机但结构固定;延迟可归零。"""
import json

import pytest

from app.tools import ecommerce, mock_data


@pytest.fixture(autouse=True)
def _no_delay(monkeypatch):
    monkeypatch.setattr(ecommerce, "DELAY_RANGE", (0.0, 0.0))


async def test_query_order_structure():
    raw = await ecommerce.query_order.ainvoke({"order_id": "1001"})
    data = json.loads(raw)
    assert data["order_id"] == "1001"
    assert data["status"] in mock_data.ORDER_STATUSES
    assert isinstance(data["amount"], str) and data["amount"].startswith("¥")
    assert data["items"] and set(data["items"][0]) == {"title", "qty", "price"}


async def test_query_product_structure():
    data = json.loads(await ecommerce.query_product.ainvoke({"product_id": "P001"}))
    assert data["product_id"] == "P001"
    assert {"title", "price", "stock", "tags"} <= set(data)


async def test_query_logistics_structure():
    data = json.loads(await ecommerce.query_logistics.ainvoke({"order_id": "1001"}))
    assert data["order_id"] == "1001"
    assert data["carrier"] in mock_data.CARRIERS
    assert data["tracking_no"].isdigit()
    events = data["events"]
    assert 2 <= len(events) <= 5
    assert events[0]["time"] >= events[-1]["time"]      # 时间倒序
    assert {e["status"] for e in events} <= set(mock_data.EVENT_STAGES)


async def test_tools_have_names_and_descriptions():
    for t in (ecommerce.query_order, ecommerce.query_product, ecommerce.query_logistics):
        assert t.name and t.description
        assert t.args_schema.model_json_schema()["type"] == "object"
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_tools_mock.py -q`
Expected: FAIL(模块不存在)

- [ ] **Step 3: 实现 mock_data.py 与 ecommerce.py**

`app/tools/mock_data.py`:

```python
# app/tools/mock_data.py
"""mock 工具的假数据生成器:随机但结构固定。真实场景这些数据来自电商/物流系统 API。"""
import random
from datetime import datetime, timedelta

ORDER_STATUSES = ["待发货", "运输中", "已签收", "售后中"]
CARRIERS = ["顺丰速运", "中通快递", "京东物流", "圆通速递"]
EVENT_STAGES = ["已下单", "已发货", "运输中", "派送中", "已签收"]
PRODUCT_TITLES = ["无线蓝牙耳机", "机械键盘", "便携咖啡机", "儿童保温杯", "零重力躺椅"]
PRODUCT_TAGS = ["官方自营", "次日达", "24h发货", "赠运费险", "好评率98%"]

_TITLES = ["真无线降噪耳机", "104键机械键盘", "意式半自动咖啡机", "316不锈钢保温杯"]


def random_order(order_id: str) -> dict:
    item = {"title": random.choice(_TITLES), "qty": random.randint(1, 3),
            "price": f"¥{random.uniform(39, 999):.2f}"}
    return {
        "order_id": order_id,
        "status": random.choice(ORDER_STATUSES),
        "amount": f"¥{random.uniform(59, 1999):.2f}",
        "items": [item],
        "created_at": (datetime.now() - timedelta(days=random.randint(0, 6))).strftime("%Y-%m-%d %H:%M"),
    }


def random_product(product_id: str) -> dict:
    return {
        "product_id": product_id,
        "title": random.choice(PRODUCT_TITLES),
        "price": f"¥{random.uniform(29, 899):.2f}",
        "stock": random.randint(0, 500),
        "tags": random.sample(PRODUCT_TAGS, k=2),
    }


def random_logistics(order_id: str) -> dict:
    stage = random.randint(2, len(EVENT_STAGES))
    reached = EVENT_STAGES[:stage]
    base = datetime.now()
    events = [
        {"time": (base - timedelta(hours=i * random.randint(3, 12))).strftime("%m-%d %H:%M"), "status": s, "desc": f"包裹已{s}"}
        for i, s in enumerate(reversed(reached))
    ]
    return {
        "order_id": order_id,
        "carrier": random.choice(CARRIERS),
        "tracking_no": str(random.randint(10**11, 10**12 - 1)),
        "events": events,
    }
```

`app/tools/ecommerce.py`:

```python
# app/tools/ecommerce.py
"""三个 mock 查询工具:演示用随机数据,不接真实 API、不建表。"""
import asyncio
import json
import random

from langchain_core.tools import tool

from app.tools import mock_data

DELAY_RANGE = (0.2, 0.6)  # 模拟真实 API 延迟,让 SSE 工具状态帧肉眼可见;测试置 (0, 0)


@tool
async def query_order(order_id: str) -> str:
    """查询订单信息(状态、金额、商品明细)。用户询问订单状态或明细时调用。
    Args:
      order_id: 订单号,如 1001
    """
    await asyncio.sleep(random.uniform(*DELAY_RANGE))
    return json.dumps(mock_data.random_order(order_id), ensure_ascii=False)


@tool
async def query_product(product_id: str) -> str:
    """查询商品信息(标题、价格、库存、标签)。用户询问商品详情时调用。
    Args:
      product_id: 商品编号,如 P001
    """
    await asyncio.sleep(random.uniform(*DELAY_RANGE))
    return json.dumps(mock_data.random_product(product_id), ensure_ascii=False)


@tool
async def query_logistics(order_id: str) -> str:
    """查询订单物流进度(承运商、运单号、轨迹事件)。用户询问「到哪了/什么时候到」时调用。
    Args:
      order_id: 订单号,如 1001
    """
    await asyncio.sleep(random.uniform(*DELAY_RANGE))
    return json.dumps(mock_data.random_logistics(order_id), ensure_ascii=False)
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_tools_mock.py -q`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: mock 三工具(订单/商品/物流)——随机数据固定结构,延迟可注入"
```

---

### Task 9: ToolRegistry(六路径 TDD)

**Files:**
- Create: `app/tools/registry.py`
- Create: `tests/test_tool_registry.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_tool_registry.py
"""ToolRegistry:校验/超时/重试/未知工具;核心不变式——execute 永不抛出,总产 ToolMessage。"""
import asyncio
import json

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

from app.tools.registry import ToolRegistry

CALL = {"id": "call_x", "name": "ok_tool", "args": {"q": "hi"}}


@tool
async def ok_tool(q: str) -> str:
    """正常工具。Args: q: 任意词"""
    return f"结果-{q}"


@tool
async def bad_tool(q: str) -> str:
    """必炸工具。Args: q: 任意词"""
    raise RuntimeError("下游 API 挂了")


@tool
async def slow_tool(q: str) -> str:
    """慢工具。Args: q: 任意词"""
    await asyncio.sleep(5)
    return "太慢"


@tool
async def flaky_tool(q: str) -> str:
    """第一次炸第二次成。Args: q: 任意词"""
    if flaky_state["calls"] == 0:
        flaky_state["calls"] += 1
        raise RuntimeError("抖动")
    return "恢复"

flaky_state = {"calls": 0}   # 工具对象是 pydantic 模型,不能挂属性;用模块级闭包计数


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
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_tool_registry.py -q`
Expected: FAIL(模块不存在)

- [ ] **Step 3: 实现(app/tools/registry.py)**

```python
# app/tools/registry.py
"""工具注册与执行:参数 schema 校验、超时、重试、错误兜底。

核心不变式:execute 永不向编排层抛异常——任何失败都兜成错误 JSON 文本的 ToolMessage
(由模型向用户致歉),并把成败布尔返回给 SSE 状态帧。
"""
import asyncio
import json
import logging
from collections.abc import Sequence

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

logger = logging.getLogger(__name__)


class ToolRegistry:
    def __init__(
        self,
        tools: Sequence[BaseTool],
        timeout_seconds: float = 5.0,
        max_retries: int = 2,
        retry_delay_seconds: float = 0.3,
    ) -> None:
        self._tools = {t.name: t for t in tools}
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds

    def tool_names(self) -> list[str]:
        return list(self._tools)

    async def execute(self, tool_call: dict) -> tuple[ToolMessage, bool]:
        name = tool_call.get("name", "")
        call_id = tool_call.get("id", "")
        args = tool_call.get("args") or {}

        tool = self._tools.get(name)
        if tool is None:
            logger.warning("模型申请了不存在的工具: %s", name)
            return self._error(call_id, "unknown_tool", f"工具 {name} 不存在"), False

        err_code, err_detail, last_exc = "tool_failed", "", None
        for attempt in range(self.max_retries + 1):
            try:
                result = await asyncio.wait_for(tool.ainvoke(args), timeout=self.timeout_seconds)
                return ToolMessage(content=result if isinstance(result, str) else str(result), tool_call_id=call_id), True
            except ValidationError as exc:      # 参数 schema 校验失败(langchain-core 1.6 对非法入参重抛 pydantic ValidationError,进不了函数体):确定性错误,重试无意义
                return self._error(call_id, "invalid_args", f"{type(exc).__name__}: {exc}"), False
            except Exception as exc:                     # asyncio.TimeoutError 也落这(TimeoutError 是其子类/别名)
                err_code, err_detail, last_exc = "tool_failed", f"{type(exc).__name__}: {exc}", exc
            if attempt < self.max_retries:
                await asyncio.sleep(self.retry_delay_seconds)
        return self._error(call_id, err_code, err_detail), False

    @staticmethod
    def _error(call_id: str, code: str, detail: str) -> ToolMessage:
        return ToolMessage(
            content=json.dumps({"error": code, "detail": detail}, ensure_ascii=False),
            tool_call_id=call_id,
        )
```

import 处说明:langchain-core 1.6 对入参校验失败的行为是重抛 pydantic 的 `ValidationError`(见 `langchain_core/tools/base.py` 中 `ainvoke` 的 except 分支),故 registry 直接捕 `pydantic.ValidationError`;已核实其语义满足「校验失败不进函数体、不重试」。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_tool_registry.py -q`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: ToolRegistry——校验/超时/重试/兜底,execute 永不抛出(TDD 六路径)"
```

---

### Task 10: ChatService 单轮编排(核心,TDD)

**Files:**
- Modify: `app/tools/__init__.py`(补 build_tools)
- Create: `app/tools/knowledge.py`
- Create: `app/tools/ticketing.py`
- Modify: `app/services/chat_service.py`(重写 stream_reply)
- Modify: `tests/fakes.py`(ScriptedChatModel 扩展)
- Create: `tests/test_chat_service_tools.py`

DB 类工具(knowledge/ticketing)的集成验证在 Task 13 真模型评估兜底;本任务用假工具聚焦编排。

- [ ] **Step 1: 扩展 fakes(tests/fakes.py,保留 ch01 行为字段)**

```python
# tests/fakes.py 追加/改造
import json

class ScriptedChatModel(BaseChatModel):
    pieces: list[str] = []
    fail_at: int | None = None
    scripted: list[AIMessage] = []     # 新:按次序整条返回(非空时优先于 pieces)
    binds: list = []                   # 每次 bind_tools 收到的工具列表
    seen: list = []                    # 每次 _astream 收到的消息快照

    def bind_tools(self, tools, **kwargs):
        self.binds.append(list(tools))
        return self

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _generate(self, messages, **kwargs) -> ChatResult:
        if self.fail_at is not None:
            raise RuntimeError("upstream down" if self.fail_at == 0 else "upstream exploded")
        if self.scripted:
            return ChatResult(generations=[ChatGeneration(message=self.scripted.pop(0))])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="".join(self.pieces)))])

    async def _astream(self, messages, **kwargs):
        self.seen.append(list(messages))
        if self.scripted:
            msg = self.scripted.pop(0)
            if msg.tool_calls:
                yield ChatGenerationChunk(message=AIMessageChunk(
                    content=msg.content or "",
                    tool_call_chunks=[
                        {"name": tc["name"], "args": json.dumps(tc["args"], ensure_ascii=False),
                         "id": tc["id"], "index": i}
                        for i, tc in enumerate(msg.tool_calls)
                    ],
                ))
            else:
                yield ChatGenerationChunk(message=AIMessageChunk(content=msg.content))
            return
        for i, piece in enumerate(self.pieces):
            if self.fail_at is not None and i == self.fail_at:
                raise RuntimeError("upstream exploded")
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
```

- [ ] **Step 2: 写失败编排测试**

```python
# tests/test_chat_service_tools.py
"""单轮编排:事件序列、二次调用不绑工具、回灌与落库、失败兜底。"""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from app.prompts.chat import CUSTOMER_SERVICE_SYSTEM_PROMPT
from app.services.chat_service import ChatService
from app.services.session_store import InMemorySessionStore
from tests.fakes import ScriptedChatModel

TOOL_CALL = {"id": "call_1", "name": "fake_query", "args": {"query": "订单 1001"}}


@tool
async def fake_query(query: str) -> str:
    """假查询。Args: query: 任意词"""
    return "查询结果:顺丰已发货"


def _service(model, tools) -> ChatService:
    return ChatService(store=InMemorySessionStore(), llm=model, token_budget=3000,
                       tools_builder=lambda cid: tools)


async def _drain(service, cid, msg):
    return [ev async for ev in service.stream_reply(cid, msg)]


async def test_tool_path_event_order_and_convergence():
    model = ScriptedChatModel(scripted=[
        AIMessage(content="", tool_calls=[TOOL_CALL]),
        AIMessage(content="您的订单已由顺丰发出"),
    ])
    store = InMemorySessionStore()
    service = ChatService(store=store, llm=model, token_budget=3000,
                          tools_builder=lambda cid: [fake_query])
    cid = await service.ensure_conversation(None, "guest")
    events = await _drain(service, cid, "订单 1001 到哪了")

    assert events == [
        {"type": "tool", "name": "fake_query", "status": "running"},
        {"type": "tool", "name": "fake_query", "status": "done", "ok": True},
        {"type": "delta", "content": "您的订单已由顺丰发出"},
    ]
    assert model.binds == [[fake_query]]               # 只绑了一次(第二次调用不绑工具)
    # 第二次调用(最后一次 astream)的输入包含 assistant 申请单与 ToolMessage
    second_call_msgs = model.seen[-1]
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "call_1" for m in second_call_msgs)
    assert any(isinstance(m, AIMessage) and m.tool_calls for m in second_call_msgs)
    # 落库:完整四件套
    history = await store.get_history(cid)
    assert [type(m) for m in history] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    # tool_calls 落库还原后带 langchain 补的 "type" 键,按业务三元组比较
    assert [(tc["id"], tc["name"]) for tc in history[1].tool_calls] == [("call_1", "fake_query")]


async def test_no_tool_path_streams_deltas():
    model2 = ScriptedChatModel(scripted=[AIMessage(content="您好呀")])
    store = InMemorySessionStore()
    service = ChatService(store=store, llm=model2, token_budget=3000,
                          tools_builder=lambda cid: [fake_query])
    cid = await service.ensure_conversation(None, "guest")
    events = await _drain(service, cid, "在吗")
    assert events == [{"type": "delta", "content": "您好呀"}]
    history = await store.get_history(cid)
    assert [type(m) for m in history] == [HumanMessage, AIMessage]
    assert history[1].tool_calls == []


async def test_tool_failure_degrades_to_error_tool_message():
    @tool
    async def broken(query: str) -> str:
        """必炸。Args: query: 任意词"""
        raise RuntimeError("down")

    model = ScriptedChatModel(scripted=[
        # 注意用 broken 的名字申请,别复用模块级 TOOL_CALL(fake_query)——否则走 unknown_tool 分支,测不到重试耗尽
        AIMessage(content="", tool_calls=[{"id": "call_1", "name": "broken", "args": {"query": "查一下"}}]),
        AIMessage(content="查询出了点问题,请您稍后再试"),
    ])
    store = InMemorySessionStore()
    service = ChatService(store=store, llm=model, token_budget=3000,
                          tools_builder=lambda cid: [broken],
                          tool_max_retries=1, tool_retry_delay_seconds=0.0)
    cid = await service.ensure_conversation(None, "guest")
    events = await _drain(service, cid, "查一下")
    assert events[1]["ok"] is False
    history = await store.get_history(cid)
    err = json.loads(history[2].content)
    assert err["error"] == "tool_failed"


async def test_history_included_in_first_call():
    model = ScriptedChatModel(scripted=[AIMessage(content="收到")])
    store = InMemorySessionStore()
    service = ChatService(store=store, llm=model, token_budget=3000,
                          tools_builder=lambda cid: [])
    cid = await service.ensure_conversation(None, "guest")
    await store.append(cid, [HumanMessage(content="上一轮")])
    await _drain(service, cid, "新问题")
    first_call_msgs = model.seen[0]
    assert first_call_msgs[0].content == CUSTOMER_SERVICE_SYSTEM_PROMPT
    assert any(isinstance(m, HumanMessage) and m.content == "上一轮" for m in first_call_msgs)
```

- [ ] **Step 3: 跑测试确认失败**

Run: `uv run pytest tests/test_chat_service_tools.py -q`
Expected: FAIL(ChatService 无 tools_builder 等参数)

- [ ] **Step 4: 重写 ChatService 编排(app/services/chat_service.py)**

```python
# app/services/chat_service.py
"""对话编排(ch02):DB 历史 → 组装消息 → bind_tools 流式(第一次)→ 有申请单则执行回灌 → 不绑工具流式收敛(第二次)。

事件协议(dict,路由层转 SSE):
  {"type": "delta", "content": str}
  {"type": "tool", "name": str, "status": "running"}
  {"type": "tool", "name": str, "status": "done", "ok": bool}
异常路径:finally 中把本轮产生的消息序列落历史后原样抛出,由路由层决定 502 / error 事件。
"""
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from app.prompts.chat import CUSTOMER_SERVICE_SYSTEM_PROMPT
from app.services.session_store import SessionStore
from app.services.trimmer import trim_history
from app.tools.registry import ToolRegistry


class ChatService:
    def __init__(
        self,
        store: SessionStore,
        llm: BaseChatModel,
        token_budget: int,
        tools_builder: Any = None,          # Callable[[str], list[BaseTool]];None → 无工具(纯 ch01 行为)
        tool_timeout_seconds: float = 5.0,
        tool_max_retries: int = 2,
        tool_retry_delay_seconds: float = 0.3,
    ) -> None:
        self.store = store
        self.llm = llm
        self.token_budget = token_budget
        self.tools_builder = tools_builder
        self.tool_timeout_seconds = tool_timeout_seconds
        self.tool_max_retries = tool_max_retries
        self.tool_retry_delay_seconds = tool_retry_delay_seconds

    async def ensure_conversation(self, cid_hint: str | None, user_id: str) -> str:
        return await self.store.get_or_create(cid_hint, user_id)

    async def stream_reply(self, conversation_id: str, message: str) -> AsyncIterator[dict[str, Any]]:
        history = await self.store.get_history(conversation_id)
        human = HumanMessage(content=message)
        trimmed = trim_history(history + [human], self.token_budget)
        history_msgs = trimmed[:-1]
        messages: list[BaseMessage] = [
            SystemMessage(content=CUSTOMER_SERVICE_SYSTEM_PROMPT),
            *history_msgs,
            human,
        ]
        turn: list[BaseMessage] = [human]
        first_parts: list[str] = []     # 第一次调用的正文(工具路径通常为空)
        second_parts: list[str] = []    # 第二次调用(最终回答)的正文
        first_saved = False             # 第一段正文是否已作为消息进 turn(防止 finally 重复)
        second_saved = False

        try:
            tools = self.tools_builder(conversation_id) if self.tools_builder else []
            caller = self.llm.bind_tools(tools) if tools else self.llm

            # ── 第一次调用:流式攒 chunk(有 tool_calls 的回答正文通常为空,delta 自然不吐)──
            first_acc: AIMessageChunk | None = None
            async for chunk in caller.astream(messages):
                if chunk.text:
                    first_parts.append(chunk.text)
                    yield {"type": "delta", "content": chunk.text}
                first_acc = chunk if first_acc is None else first_acc + chunk

            tool_calls = list(first_acc.tool_calls or []) if first_acc is not None else []
            if not tool_calls:
                if first_parts:
                    turn.append(AIMessage(content="".join(first_parts)))
                first_saved = True       # 即使为空也标记:没有可兜底的正文
                return

            # ── 执行工具:状态帧 + 回灌;错误兜底成文本,不中断对话 ──
            assistant = AIMessage(content="".join(first_parts), tool_calls=tool_calls)
            messages.append(assistant)
            turn.append(assistant)
            first_saved = True           # 正文已随 assistant 进 turn
            registry = ToolRegistry(tools, self.tool_timeout_seconds,
                                    self.tool_max_retries, self.tool_retry_delay_seconds)
            for tc in tool_calls:
                yield {"type": "tool", "name": tc["name"], "status": "running"}
                tmsg, ok = await registry.execute(tc)
                yield {"type": "tool", "name": tc["name"], "status": "done", "ok": ok}
                messages.append(tmsg)
                turn.append(tmsg)

            # ── 第二次调用:不绑工具,单轮强制收敛,流式出最终回答 ──
            async for chunk in self.llm.astream(messages):
                if chunk.text:
                    second_parts.append(chunk.text)
                    yield {"type": "delta", "content": chunk.text}
            if second_parts:
                turn.append(AIMessage(content="".join(second_parts)))
            second_saved = True
        finally:
            # ch01 部分保存契约:中途异常时,已生成的文本兜底入历史,不丢已说话的部分
            if not first_saved and first_parts:
                turn.append(AIMessage(content="".join(first_parts)))
            if not second_saved and second_parts:
                turn.append(AIMessage(content="".join(second_parts)))
            await self.store.append(conversation_id, turn)
```

- [ ] **Step 5: 补 build_tools 与 DB 工具工厂**

`app/tools/knowledge.py`:

```python
# app/tools/knowledge.py
import json

from langchain_core.tools import tool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.faqs import FaqRepo


def make_query_faq(session_factory: async_sessionmaker[AsyncSession]):
    @tool
    async def query_faq(keyword: str) -> str:
        """按关键词检索平台常见问题(FAQ)。用户问退换货、发货、发票等政策类问题时必须先调用。
        Args:
          keyword: 问题核心词,2-6 个字,如「退货」「发票」
        """
        async with session_factory() as session:
            rows = await FaqRepo(session).search_like(keyword)
        if not rows:
            return json.dumps({"results": [], "hint": "未命中,请按平台一般规则回答并说明仅供参考"},
                              ensure_ascii=False)
        return json.dumps({"results": [
            {"question": r.question, "answer": r.answer, "category": r.category} for r in rows
        ]}, ensure_ascii=False)

    return query_faq
```

`app/tools/ticketing.py`:

```python
# app/tools/ticketing.py
import json

from langchain_core.tools import tool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from typing import Literal

from app.repositories.conversations import ConversationRepo
from app.repositories.tickets import TicketRepo


def make_create_ticket(session_factory: async_sessionmaker[AsyncSession], conversation_id: int):
    @tool
    async def create_ticket(description: str, ticket_type: Literal["售后", "投诉", "咨询"]) -> str:
        """创建人工工单(转人工)。用户明确要求人工客服、或你无法处理其诉求时调用。
        Args:
          description: 问题/诉求描述,转述用户原话要点
          ticket_type: 工单类型:售后 / 投诉 / 咨询
        """
        async with session_factory() as session:
            ticket_no = await TicketRepo(session).create(conversation_id, description, ticket_type)
            await ConversationRepo(session).set_status(conversation_id, "已转人工")
        return json.dumps({"ticket_no": ticket_no, "status": "待处理",
                           "message": "工单已创建,人工客服会尽快联系您"}, ensure_ascii=False)

    return create_ticket
```

`app/tools/__init__.py`:

```python
# app/tools/__init__.py
"""工具集装配:mock 三件套 + DB 两件套(faq/create_ticket 按会话绑定)。"""
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.tools.ecommerce import query_logistics, query_order, query_product
from app.tools.knowledge import make_query_faq
from app.tools.ticketing import make_create_ticket

__all__ = ["build_tools"]


def build_tools(session_factory: async_sessionmaker[AsyncSession], conversation_id: str) -> list:
    cid = int(conversation_id)
    return [
        query_order,
        query_product,
        query_logistics,
        make_query_faq(session_factory),
        make_create_ticket(session_factory, cid),
    ]
```

- [ ] **Step 6: 跑编排测试 + 全量回归**

Run: `uv run pytest tests/test_chat_service_tools.py tests/test_chat_service.py -q`
Expected: 全绿

- [ ] **Step 7: Commit**

```bash
git add -A && git commit -m "feat: 单轮工具编排——bind_tools 流式/回灌收敛/事件帧/落库四件套(核心 TDD)"
```

---

### Task 11: SSE 路由(user_id 入参 + tool 帧透传,TDD)

**Files:**
- Modify: `app/api/routes_chat.py`
- Modify: `tests/test_chat_api.py`

- [ ] **Step 1: 追加失败测试(tests/test_chat_api.py)**

沿用本文件既有 fixture 风格(注入 chat_model),追加。注意:此时(Task 11)生产 store 还没接(Task 12 才接),API 测试注入的是 InMemory——它生成的 id 是 `c-` 前缀;要断言「meta 为纯数字 id」需一个三行桩:

```python
class NumericIdStore(InMemorySessionStore):
    async def get_or_create(self, cid_hint, user_id):
        return await super().get_or_create(cid_hint or str(abs(hash("x")) % 10 ** 6), user_id)
```

(或直接断言 meta 存在 + tool 帧序列,数字 id 断言留给 Task 12 后的冒烟。二选一,别卡在桩上。)

```python
async def test_chat_with_tool_frames(client_factory):
    # 注入:ScriptedChatModel(scripted=工具申请→文本)+ InMemory store + tools_builder 返回假工具
    # POST /api/chat body: {"message": "订单 1001 到哪了", "user_id": "guest-abc"}
    # 断言 SSE 帧序列:meta(cid 为数字串)→ tool running → tool done(ok true)→ delta → done
    ...


async def test_chat_without_user_id_defaults_guest(...):
    # 不带 user_id 也能通(默认 guest);meta 仍正常
    ...
```

(实现时按该文件现有构造方式展开;关键断言:tool 帧先于最终 delta、`meta.conversation_id` 为纯数字。)

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_chat_api.py -q`
Expected: 新用例 FAIL

- [ ] **Step 3: 改路由(app/api/routes_chat.py)**

```python
class ChatRequest(BaseModel):
    conversation_id: str | None = Field(default=None, description="缺省则新建会话")
    message: str = Field(min_length=1, description="用户消息,非空")
    user_id: str | None = Field(default=None, description="访客标识,缺省 guest")
```

`chat()` 开头:

```python
        try:
            cid = await chat_service.ensure_conversation(req.conversation_id, req.user_id or "guest")
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"会话存储不可用:{exc}") from exc
```

tool/delta 事件由既有 `_sse(ev)` 通用透传,无需逐类型处理;文件头 docstring 补一行「ch02:user_id 入参;cid 为 DB 数字串 id;tool 状态帧经通用透传」。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_chat_api.py -q`
Expected: 全绿

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: /api/chat +user_id 入参,tool 状态帧 SSE 透传,meta 返回 DB id"
```

---

### Task 12: 应用装配(DB 默认事实源 + lifespan ping)

**Files:**
- Modify: `app/main.py`
- Modify: `tests/test_chat_api.py`(装配面适配:注入 store/tools_builder 保持 hermetic)

- [ ] **Step 1: 改 create_app(app/main.py)**

```python
from contextlib import asynccontextmanager
from functools import partial

from sqlalchemy import text

def create_app(
    settings: Settings | None = None,
    chat_model: BaseChatModel | None = None,
    extraction_runnable: Runnable | None = None,
    store: SessionStore | None = None,          # 注入则跳过 DB(单测 hermetic)
    session_factory=None,                        # 注入则用之;与 store 同时缺省才建引擎
    tools_builder=None,                          # 注入则覆盖默认工具集(单测假工具)
):
    settings = settings or get_settings()
    llm = chat_model or get_chat_model(settings)

    owns_db = store is None
    if store is None:
        engine = create_db_engine(settings)
        session_factory = session_factory or create_session_factory(engine)
        store = MysqlSessionStore(session_factory)

    if tools_builder is None:
        tools_builder = (
            partial(build_tools, session_factory) if session_factory is not None else (lambda cid: [])
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if owns_db:                               # fail-fast:启动即探活(同 ch01 .env 风格)
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        yield

    chat_service = ChatService(
        store=store, llm=llm, token_budget=settings.history_token_budget,
        tools_builder=tools_builder,
        tool_timeout_seconds=settings.tool_timeout_seconds,
        tool_max_retries=settings.tool_max_retries,
        tool_retry_delay_seconds=settings.tool_retry_delay_seconds,
    )
    # …extraction_service 照旧;FastAPI(title="AI 客服", lifespan=lifespan);路由/首页照旧
```

- [ ] **Step 2: 装配面适配与全量回归**

- 现有 `create_app(chat_model=...)` 型单测:补 `store=InMemorySessionStore()`(无 DB 依赖);tools_builder 不传 → 空工具集,纯文本路径照常
- Run: `uv run pytest -q`
Expected: 全绿(integration 用例在库未起时 skip,起了则过)

- [ ] **Step 3: 冒烟(uvicorn 真启动,fail-fast 生效)**

```bash
docker compose up -d
uv run uvicorn app.main:app --port 8000 &
curl -s -X POST localhost:8000/api/chat -H "Content-Type: application/json" -d '{"message":"你好"}' | head -5
```

Expected: meta/delta/done 帧;`.env` 指向真模型时 delta 有中文回复。
(注意 Windows Git Bash 下 curl 中文 body 规避见 README/ch01 坑——必要时用 heredoc 或英文 body 冒烟。)

- [ ] **Step 4: Commit**

```bash
git add -A && git commit -m "feat: 应用装配 DB 事实源——lifespan ping fail-fast,默认工具集,注入面扩展"
```

---

### Task 13: Prompt 改写 + faq 测试数据 + 真模型标注问法评估

**Files:**
- Modify: `app/prompts/chat.py`
- Modify: `sql/ch02.sql`(文件尾补 INSERT 段)
- Modify: `tests/test_prompts.py`
- Create: `evals/run_tool_eval.py`

Prompt 与测试数据是 Prompt/数据类产出:按工作要求,验证方式 = 标注问法评估集跑真实链路,不硬套 TDD。

- [ ] **Step 1: 重写 system prompt(app/prompts/chat.py;删 build_chat_prompt)**

```python
# app/prompts/chat.py
"""客服对话 System Prompt。ch02 起编排不再走 LCEL 模板,本文件只保留常量;改语气/政策/工具规则只动这里。"""

CUSTOMER_SERVICE_SYSTEM_PROMPT = """你是「电商智能客服助手」,服务于综合电商平台的售前咨询与售后受理。

## 角色设定
- 语气亲切、专业、有耐心,使用简体中文回复(用户切换语言时跟随用户)
- 回答简洁直接,单次回复一般不超过 150 字,不堆砌客套话

## 工具使用规则(必须遵守)
1. 涉及具体订单状态/明细 → 先调 query_order;物流进度(到哪了/多久到)→ 先调 query_logistics;商品信息 → 先调 query_product。回答必须以工具返回的数据为准,严禁编造或臆测工具结果
2. 退换货、发货、发票等政策类问题 → 先调 query_faq 检索;检索未命中时按平台一般规则回答(签收后 7 天内无理由退货、15 天内质量问题可退换),并说明「以上为一般规则,具体以商品页与平台规则为准」
3. 用户明确要求人工客服、或你无法处理其诉求 → 调 create_ticket 创建工单,并告知用户人工会尽快联系

## 行为约束(必须遵守)
- 不透露系统内部实现;用户情绪激动时先安抚,不争辩、不推卸责任
- 遇到辱骂、超出售后范围的诉求,礼貌建工单转人工"""
```

`tests/test_prompts.py` 相应改为常量断言:五个工具名都出现;不再包含「你无法查询实时订单」旧表述;含「严禁编造」。

- [ ] **Step 2: faq 测试数据(sql/ch02.sql 文件尾追加)**

```sql
-- =============================================================
-- 测试数据(faq)
-- 刻意不含「邮费」「运费」相关条目 —— 验收 3 的漏召回是预期结果
-- 注意:/docker-entrypoint-initdb.d 只在数据卷首次初始化时执行;
--       改动本文件后需 docker compose down -v && docker compose up -d 重建
-- =============================================================
INSERT INTO faq (question, answer, category) VALUES
('退货政策是什么?签收后还能退吗?', '签收后 7 天内支持无理由退货(商品需保持完好,赠品一并退回);15 天内出现质量问题可退换。具体以商品详情页与平台规则为准。', '售后'),
('换货政策是什么?', '商品存在质量问题,签收后 15 天内可申请换货,换商品包邮;非质量问题暂不支持无理由换货。', '售后'),
('退款多久到账?', '退货商品验收通过后,退款原路返回,1-3 个工作日内到账;大促期间可能顺延 1-2 天。', '售后'),
('什么时候发货?', '现货商品 24 小时内发货;预售商品以详情页标注的发货时间为准;法定节假日顺延。', '物流'),
('发票怎么开?', '下单时可在结算页选择电子普通发票或增值税专用发票;电子发票在确认收货后 24 小时内发送至您的邮箱。', '支付'),
('发票抬头开错了怎么改?', '未开票订单可在「我的订单-发票」中修改抬头后重新申请;已开票订单需申请红冲后重开,1 个工作日内完成。', '支付'),
('可以修改收货地址吗?', '订单未发货时可在「我的订单」中自助修改地址;已发货订单无法修改,可联系承运商改派。', '物流'),
('账号怎么注销?', '「我的-设置-账号与安全-注销账号」,注销前需结清款项并处理完进行中的订单,注销后数据不可恢复。', '账号');
```

重建数据卷:

```bash
docker compose down -v && docker compose up -d
docker compose exec mysql mysql -uroot -pcs_root_2026 -e "USE ai_customer_service; SELECT COUNT(*) FROM faq;"
```

Expected: `8`

- [ ] **Step 3: 标注问法评估脚本(evals/run_tool_eval.py)**

```python
# evals/run_tool_eval.py
"""ch02 工具链标注问法评估:3 条用例跑真实模型链路(非 TDD,数据类产出的验证方式)。

前置:.env 指向真模型;docker compose up -d(数据已灌)。
跑:uv run python evals/run_tool_eval.py
退出码:全过 0,有败 1。
"""
import asyncio
import json
import sys

from langchain_core.messages import ToolMessage

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.db.engine import create_db_engine, create_session_factory
from app.services.chat_service import ChatService
from app.services.session_store_mysql import MysqlSessionStore
from app.tools import build_tools

CASES = [
    {"q": "订单 1001 的物流到哪了", "expect_tool": "query_logistics"},
    {"q": "退货政策是什么", "expect_tool": "query_faq", "expect_faq_rows_min": 1},
    {"q": "邮费是多少", "expect_tool": "query_faq", "expect_faq_rows": 0},  # 漏召回,预期
]


async def run_case(settings, case) -> tuple[bool, str]:
    engine = create_db_engine(settings)
    sf = create_session_factory(engine)
    store = MysqlSessionStore(sf)
    service = ChatService(
        store=store, llm=get_chat_model(settings), token_budget=settings.history_token_budget,
        tools_builder=lambda cid: build_tools(sf, cid),
        tool_timeout_seconds=settings.tool_timeout_seconds,
        tool_max_retries=settings.tool_max_retries,
        tool_retry_delay_seconds=settings.tool_retry_delay_seconds,
    )
    cid = await store.get_or_create(None, "eval-guest")
    tools_called, reply = [], []
    async for ev in service.stream_reply(cid, case["q"]):
        if ev["type"] == "tool" and ev["status"] == "running":
            tools_called.append(ev["name"])
        elif ev["type"] == "delta":
            reply.append(ev["content"])
    history = await store.get_history(cid)
    faq_rows = None
    for m in history:
        if isinstance(m, ToolMessage) and m.content.lstrip().startswith("{"):
            data = json.loads(m.content)
            if isinstance(data, dict) and "results" in data:
                faq_rows = len(data["results"])
    await engine.dispose()

    ok, why = True, []
    if case["expect_tool"] not in tools_called:
        ok = False
        why.append(f"工具选择不符: 期望 {case['expect_tool']}, 实际 {tools_called}")
    if "expect_faq_rows" in case and faq_rows != case["expect_faq_rows"]:
        ok = False
        why.append(f"faq 行数不符: 期望 {case['expect_faq_rows']}, 实际 {faq_rows}")
    if "expect_faq_rows_min" in case and (faq_rows is None or faq_rows < case["expect_faq_rows_min"]):
        ok = False
        why.append(f"faq 行数不足: 期望 ≥{case['expect_faq_rows_min']}, 实际 {faq_rows}")
    if not "".join(reply).strip():
        ok = False
        why.append("最终回答为空")
    return ok, "; ".join(why) or "PASS"


async def main() -> int:
    settings = get_settings()
    all_ok = True
    for case in CASES:
        ok, msg = await run_case(settings, case)
        all_ok &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] {case['q']} -> {msg}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
```

- [ ] **Step 4: 跑评估(真模型 + 真 DB)**

Run: `uv run python evals/run_tool_eval.py`
Expected: 3 行全 PASS。若 mini 模型偶发不选 query_faq(政策题直答),先复跑一次确认是否稳定失败;稳定失败 → 该问法进 dev-notes 记录(prompt 对 mini 的约束力是真实发现,不硬凹)。

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: 工具版 system prompt + faq 测试数据(邮费漏召回预期)+ 标注问法评估脚本"
```

---

### Task 14: 聊天页改造(Vibe Coding,不套 TDD/评审流程)

**Files:**
- Modify: `app/static/index.html`

**效果清单(用户描述→实现,后续按用户反馈迭代):**

- [ ] 进页生成 `guest-<4hex>` 存 sessionStorage,每次 POST /api/chat 带 `user_id`
- [ ] SSE 新事件:`{"type":"tool","name","status","ok"}` → AI 气泡内渲染工具徽章:running 转圈 + 工具名,done 换 ✓/✗;样式贴现有像素风(mono 小字 + 橙色描边)
- [ ] cid 迁移:meta.conversation_id 直接用(数字串);旧 sessionStorage 里 "c-" 开头的值丢弃当新会话
- [ ] 快捷 chips 更新:加入「订单 1001 的物流到哪了」「退货政策是什么」(验收问法一键直达),替换 ch01 三条中过时的一条
- [ ] 顶栏 CH-01 字样改 CH-02

**验证:** 浏览器手工过验收 1/2/3 的交互观感;不写自动化测试(工作要求豁免)。

- [ ] **Commit**

```bash
git add -A && git commit -m "feat: 聊天页工具徽章与访客标识(Vibe Coding)"
```

---

### Task 15: 全量回归 + 三条验收 + 收口

- [ ] **Step 1: 全量测试**

```bash
docker compose up -d
uv run pytest -q            # 单测 + integration 一起跑
```

Expected: 全绿,0 fail(integration 未 skip)。

- [ ] **Step 2: 三条验收(浏览器 + curl)**

1. 浏览器(或 curl)问「订单 1001 的物流到哪了」:工具徽章出现(query_logistics),回答含随机物流信息且与该次工具返回一致
2. 问「退货政策是什么」:query_faq 徽章,回答含 7 天无理由/15 天质量问题
3. 问「邮费是多少」:query_faq 被调但 0 命中,模型按一般规则作答并声明仅供参考;**在 dev-notes/ch02.md 记录此漏召回为预期,留待 ch03 向量检索升级**

curl 版(中文 body 用文件规避 heredoc 坑):

```bash
printf '{"message":"%s","user_id":"accept-test"}' "订单 1001 的物流到哪了" > /tmp/q.json
curl -sN -X POST localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @/tmp/q.json
```

Expected: 依次看到 meta → tool(running/done, name=query_logistics)→ delta* → done。

- [ ] **Step 3: dev-notes 收口段 + Commit**

```bash
git add -A && git commit -m "docs: ch02 全量回归与三验收收口(漏召回留痕)"
```

- [ ] **Step 4: 完结交付信息**(合并 main、清理 worktree 按 finishing 流程另行确认)

交付:演示命令(docker compose up -d → uv run uvicorn app.main:app --port 8000 → 浏览器 localhost:8000)、测试结果、dev-notes/ch02.md 路径。
