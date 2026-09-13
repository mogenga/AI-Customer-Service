# app/db/engine.py
"""异步引擎与会话工厂。URL 组装见 Settings.db_url;池化随进程生命周期,不手动 dispose(除测试)。"""
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings


def create_db_engine(settings: Settings):
    return create_async_engine(settings.db_url, pool_pre_ping=True, pool_recycle=3600)


def create_session_factory(engine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)
