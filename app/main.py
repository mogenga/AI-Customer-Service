# app/main.py
"""应用装配。DB 是会话历史的事实源(ch02);测试经 create_app 注入假模型/假存储;生产入口 `uvicorn app.main:app`。

用 PEP 562 的模块 __getattr__ 延迟创建 `app`:import app.main 不触发配置加载,
单测在无 .env 环境也能收集运行;只有真正启动服务时才读 .env 并 fail-fast。

装配规则(注入面,单测 hermetic 的关键):
- store 注入 → 全程不碰 DB:不建引擎,lifespan 也不 ping(InMemory 存储的单测零 DB 依赖)
- store 缺省(生产)→ 建 engine + MysqlSessionStore,并在 lifespan 里 `SELECT 1` 探活:
  DB 连不上启动即拒,而不是让第一个请求吃 503
- session_factory 注入而 store 缺省 → 用注入工厂建 MysqlSessionStore(引擎仍由本函数建,仍 ping)
- tools_builder 注入 → 覆盖默认工具集(单测假工具);缺省时有 session_factory 则
  partial(build_tools, session_factory, low_conf_sink=…) 五件套,否则(InMemory 单测形态)
  空工具集退回纯文本行为。ChatService 以 (conversation_id, 用户原话) 两个位置参调用
  tools_builder,partial 之后正好落到 build_tools 的 (conversation_id, user_message) 位置。
  low_conf_sink 同款规则:仅生产形态构造(检索闸+自评闸共用落池通道)

组合语义:store 注入时以 store 为准(不建引擎、不 ping),且默认工具集为空——build_tools
的数字串 cid 契约只有自建引擎的生产路径能满足;注入 session_factory 又要真工具,请同时
显式注入 tools_builder。仅注入 session_factory 时 store 缺省,会另建引擎——lifespan 探的
是这个新引擎,而非注入 factory 所绑的那个(该路径当前无调用方,仅留作扩展)。
job_runner 的组合语义(设计决定):显式注入 → 无论引擎形态都挂 /api/jobs(单测可在
InMemory 形态打 API);缺省时仅生产形态(自建引擎)构造
JobRunner(build_default_registry(session_factory, settings))(四个 kb 作业,T12;
懒构造依赖,装配期零外呼),InMemory 单测形态不挂。runner 同时挂 app.state.jobs。
"""
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.jobs import JobRunner, build_default_registry
from app.core.llm import get_chat_model
from app.db.engine import create_db_engine, create_session_factory
from app.services.chat_service import ChatService
from app.services.extraction_service import ExtractionService
from app.services.low_confidence_sink import make_low_conf_sink
from app.services.session_store import SessionStore
from app.services.session_store_mysql import MysqlSessionStore
from app.tools import build_tools
from app.api.routes_chat import create_chat_router
from app.api.routes_extract import create_extract_router
from app.api.routes_jobs import create_jobs_router
from app.api.routes_kb import create_kb_router
from app.api.routes_rag_eval import create_rag_eval_router


def create_app(
    settings: Settings | None = None,
    chat_model: BaseChatModel | None = None,
    extraction_runnable: Runnable | None = None,
    store: SessionStore | None = None,       # 注入则跳过 DB(单测 hermetic)
    session_factory: async_sessionmaker[AsyncSession] | None = None,  # 注入则用之;与 store 同缺省才建引擎
    # 注入则覆盖默认工具集(单测假工具);签名同 ChatService 调用形态 (conversation_id, 用户原话)
    tools_builder: Callable[[str, str], Sequence[BaseTool]] | None = None,
    job_runner: JobRunner | None = None,  # 注入则无论引擎形态都挂 /api/jobs(测试 fake registry)
):
    settings = settings or get_settings()
    llm = chat_model or get_chat_model(settings)

    # DB 事实源:store 注入(单测)则不建引擎,lifespan 是否 ping 也随引擎而定
    engine = None if store is not None else create_db_engine(settings)
    if engine is not None:
        session_factory = session_factory or create_session_factory(engine)
        store = MysqlSessionStore(session_factory)

    # ch04 拒答双闸共用的落池通道:生产形态(自建引擎)构造,注入 build_tools(检索闸)
    # 与 ChatService(自评闸);InMemory 单测形态两者皆 None(不落池,ch01 行为)
    low_conf_sink = make_low_conf_sink(session_factory) if engine is not None else None

    if tools_builder is None:
        # build_tools 要求数字串 cid(DB store 产物,见其注释):只有自建引擎的生产路径
        # 给默认五件套;注入 store(可能是 InMemory 的 c- 前缀 id)时一律空工具集,
        # 退回 ch01 纯文本行为——要真工具请显式注入 tools_builder
        tools_builder = (
            partial(build_tools, session_factory, low_conf_sink=low_conf_sink)
            if engine is not None else lambda cid, user_message=None: []
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # fail-fast:启动即探活,DB 连不上直接拒启;注入 store 的路径无引擎、自然不 ping
        if engine is not None:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        yield

    chat_service = ChatService(
        store=store,
        llm=llm,
        token_budget=settings.history_token_budget,
        tools_builder=tools_builder,
        tool_timeout_seconds=settings.tool_timeout_seconds,
        tool_max_retries=settings.tool_max_retries,
        tool_retry_delay_seconds=settings.tool_retry_delay_seconds,
        low_conf_sink=low_conf_sink,
        # per-tool 超时预算:query_faq 含改写 LLM+embed+hybrid+rerank 多外呼,通用 5s 撑不住
        tool_timeouts={"query_faq": settings.faq_tool_timeout_seconds},
    )
    # 提取链按 spec §5.3 用 temperature=0:生产路径单独建低温实例(与对话模型互不影响);
    # 注入 chat_model(测试)时直接复用注入对象;注入 extraction_runnable(路由测试)时无需模型
    extraction_service = ExtractionService(
        llm=(chat_model or get_chat_model(settings, temperature=0)) if extraction_runnable is None else None,
        settings=settings,
        override_runnable=extraction_runnable,
    )

    app = FastAPI(title="AI 客服", lifespan=lifespan)
    app.state.store = store
    app.include_router(create_chat_router(chat_service, settings))
    app.include_router(create_extract_router(extraction_service, settings))
    # 知识库录入页(/kb):DB 支撑的管理页,仅在自建引擎的生产形态挂载(InMemory 单测形态无 DB 依赖)
    if engine is not None:
        # 懒构造 embedder/store,装配期不依赖 SiliconFlow/Milvus 在线
        app.include_router(create_kb_router(session_factory, settings))
        # ch04 评估报告/编造台账(/api/rag-eval):同款条件;artifact_path 用默认
        # data/rag_eval.json 真文件(只读产物,指标不在 web 层重算)
        app.include_router(create_rag_eval_router(session_factory, settings))

    # ch04 作业运行器(白名单见 app/core/jobs.py):显式注入(测试 fake registry)→ 无论引擎
    # 形态都挂(设计决定:显式注入即强制挂载);缺省仅生产形态构造 build_default_registry
    # 四作业注册表(/kb 五 POST 直调端点已随之删除,spec §7「不留第二入口」);
    # InMemory 单测形态不挂(无作业可跑)
    if job_runner is None and engine is not None:
        job_runner = JobRunner(build_default_registry(session_factory, settings))
    if job_runner is not None:
        app.state.jobs = job_runner  # 页面/诊断取用(T12 定名)
        app.include_router(create_jobs_router(job_runner))

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        """客服对话页(自包含单文件,同源无 CORS)。"""
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/kb", include_in_schema=False)
    async def kb() -> FileResponse:
        """知识库录入页(材料清单/切块预览/手工录入/向量化补 Pending/检索自测)。"""
        return FileResponse(Path(__file__).parent / "static" / "kb.html")

    # 页面只是静态文件,InMemory 形态也挂;数据接口未挂载时页面容错显示「去跑一次」
    @app.get("/rag-eval", include_in_schema=False)
    async def rag_eval() -> FileResponse:
        """RAG 评估报告页(只读产物渲染 + 编造台账处置 + 就地重跑)。"""
        return FileResponse(Path(__file__).parent / "static" / "rag_eval.html")

    return app


def __getattr__(name: str):
    if name == "app":
        app = create_app()
        globals()["app"] = app  # 记忆化:后续访问复用同一实例(惰性与 fail-fast 不变)
        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
