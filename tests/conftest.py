# tests/conftest.py
"""集成测试基座:MySQL/Milvus 探活 + 每测试独立的 engine/session_factory(同事件循环内建毁)。"""
import os
import socket

import pytest

# pymilvus 导入副作用(pymilvus/settings.py 模块级 load_dotenv()):把 CWD 的 .env
# 全量注入 os.environ(只补缺不覆盖),击穿测试「_env_file=None 封闭」假设——
# test_config 断言 embed_api_key=="" 会吃到泄漏的真实 key。pytest 先收集导入全部
# 测试模块再开跑,故任何测试文件 import 到 pymilvus 就污染全会话。conftest 先于
# 所有测试模块导入:在此抢先引 pymilvus,再把 load_dotenv 注入的键逐一回滚。
# 只删「新增键」即精确还原(override=False 不改已有键);生产代码不受影响(get_settings 本就读 .env)。
_PRE_PYMILVUS_ENV = frozenset(os.environ)
import pymilvus  # noqa: E402  触发其 load_dotenv,好在下方统一回滚

for _key in set(os.environ) - _PRE_PYMILVUS_ENV:
    del os.environ[_key]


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


def milvus_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 19530), timeout=0.5):
            return True
    except OSError:
        return False


@pytest.fixture
async def milvus_client():
    """真 Milvus 探活 fixture;集合名随机,测试结束 drop 并关连接,互不污染。"""
    if not milvus_up():
        pytest.skip("Milvus(127.0.0.1:19530)未启动:先 docker compose up -d")
    import uuid

    from pymilvus import AsyncMilvusClient

    client = AsyncMilvusClient("http://127.0.0.1:19530")
    collection = f"t_{uuid.uuid4().hex[:12]}"
    try:
        yield client, collection
    finally:
        # try/finally:测试体炸也照样 drop+close,连接与集合不留尸
        if await client.has_collection(collection):
            await client.drop_collection(collection)
        await client.close()
