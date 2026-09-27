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


@pytest.fixture
async def clean_knowledge_tables(session_factory):
    """ch03 集成测试表隔离:每测试前清空两表(persistent DB 共享,防跨文件字母序污染)。

    注意:跑过 ch03 集成测试后知识表会被清空/只剩测试残留,演示验收前需重跑 build_knowledge。
    """
    from sqlalchemy import text

    async with session_factory() as s:
        await s.execute(text("DELETE FROM qa_extraction_staging"))
        await s.execute(text("DELETE FROM knowledge_chunks"))
        await s.commit()
    yield
