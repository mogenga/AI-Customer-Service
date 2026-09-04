# tests/test_extract_api.py
import httpx
from langchain_core.runnables import RunnableLambda

from app.core.config import Settings
from app.main import create_app
from app.services.schemas import AfterSalesExtraction, IssueType


def _settings():
    return Settings(
        _env_file=None,  # 封闭化:防真实 .env 串味
        llm_base_url="https://api.deepseek.com",
        llm_api_key="sk-test",
        llm_model="deepseek-chat",
    )


def _fake_extraction():
    return RunnableLambda(
        lambda _: AfterSalesExtraction(
            order_id="2025091200456", issue_type=IssueType.EXCHANGE, expected_solution="换小一码"
        )
    )


async def test_extract_returns_fields():
    app = create_app(_settings(), extraction_runnable=_fake_extraction())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/extract", json={"text": "尺码大了想换"})
    assert resp.status_code == 200
    body = resp.json()
    # str-Enum 经 model_dump() 序列化为中文值
    assert body == {
        "order_id": "2025091200456",
        "issue_type": "换货",
        "expected_solution": "换小一码",
    }
    assert resp.headers["cache-control"] == "no-store"


async def test_extract_empty_text_422():
    app = create_app(_settings(), extraction_runnable=_fake_extraction())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/extract", json={"text": ""})
    assert resp.status_code == 422


async def test_extract_parse_failure_502():
    def boom(_):
        raise ValueError("llm 返回跑飞")

    app = create_app(_settings(), extraction_runnable=RunnableLambda(boom))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.post("/api/extract", json={"text": "随便"})
    assert resp.status_code == 502
    assert "解析" in resp.json()["detail"]


async def test_health():
    app = create_app(_settings(), extraction_runnable=_fake_extraction())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        resp = await client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "model": "deepseek-chat"}
