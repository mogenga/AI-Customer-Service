# app/main.py
"""应用装配。测试经 create_app 注入假模型;生产入口 `uvicorn app.main:app`。

用 PEP 562 的模块 __getattr__ 延迟创建 `app`:import app.main 不触发配置加载,
单测在无 .env 环境也能收集运行;只有真正启动服务时才读 .env 并 fail-fast。
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.core.config import Settings, get_settings
from app.core.llm import get_chat_model
from app.services.chat_service import ChatService
from app.services.extraction_service import ExtractionService
from app.services.session_store import InMemorySessionStore
from app.api.routes_chat import create_chat_router
from app.api.routes_extract import create_extract_router


def create_app(
    settings: Settings | None = None,
    chat_model: BaseChatModel | None = None,
    extraction_runnable: Runnable | None = None,
):
    settings = settings or get_settings()
    llm = chat_model or get_chat_model(settings)

    store = InMemorySessionStore()
    chat_service = ChatService(store=store, llm=llm, token_budget=settings.history_token_budget)
    # 提取链按 spec §5.3 用 temperature=0:生产路径单独建低温实例(与对话模型互不影响);
    # 注入 chat_model(测试)时直接复用注入对象;注入 extraction_runnable(路由测试)时无需模型
    extraction_service = ExtractionService(
        llm=(chat_model or get_chat_model(settings, temperature=0)) if extraction_runnable is None else None,
        settings=settings,
        override_runnable=extraction_runnable,
    )

    app = FastAPI(title="AI 客服")
    app.state.store = store
    app.include_router(create_chat_router(chat_service, settings))
    app.include_router(create_extract_router(extraction_service, settings))

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        """客服对话页(自包含单文件,同源无 CORS)。"""
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    return app


def __getattr__(name: str):
    if name == "app":
        app = create_app()
        globals()["app"] = app  # 记忆化:后续访问复用同一实例(惰性与 fail-fast 不变)
        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
