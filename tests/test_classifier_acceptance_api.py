# tests/test_classifier_acceptance_api.py
"""验收面板 API:报告缺失 → present=False + hint;试分类代理成功/服务离线 → 503。

纯文件 + fake client,不碰 DB、不真连 :8110(旁路服务)。
"""
import json
from pathlib import Path

import httpx
from fastapi import FastAPI

from app.api.routes_classifier import create_classifier_router
from app.core.config import Settings


def _settings(**over) -> Settings:
    kw = dict(_env_file=None, llm_base_url="https://x", llm_api_key="k", llm_model="m")
    kw.update(over)
    return Settings(**kw)


def _client(tmp_path: Path, **over) -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(create_classifier_router(
        _settings(**over), reports_dir=tmp_path / "reports", dataset_dir=tmp_path / "dataset"))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


class FakeResp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FakeHttp:
    def __init__(self, payload):
        self.payload, self.calls = payload, []

    async def post(self, url, json):
        self.calls.append({"url": url, "json": json})
        return FakeResp(self.payload)


class DownHttp:
    async def post(self, url, json):
        raise httpx.ConnectError("connection refused")


async def test_overview_all_absent(tmp_path):
    async with _client(tmp_path) as c:
        d = (await c.get("/api/classifier/overview")).json()
    assert set(d["reports"]) == {"eval", "train", "export", "classify"}
    assert all(r["present"] is False and r["hint"] for r in d["reports"].values())
    assert d["dataset"] == {"train": 0, "val": 0, "test": 0}


async def test_overview_reads_reports_and_dataset(tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "dataset").mkdir()
    (tmp_path / "reports" / "eval_report.json").write_text(
        json.dumps({"test_size": 96, "micro": {"f1": 0.9662}}, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "dataset" / "train.jsonl").write_text('{"text":"a","labels":["物流"]}\n', encoding="utf-8")
    (tmp_path / "dataset" / "test.jsonl").write_text('{"text":"b","labels":["物流"]}\n\n', encoding="utf-8")
    async with _client(tmp_path) as c:
        d = (await c.get("/api/classifier/overview")).json()
    assert d["reports"]["eval"]["present"] is True
    assert d["reports"]["eval"]["micro"]["f1"] == 0.9662
    assert d["reports"]["train"]["present"] is False
    assert d["dataset"] == {"train": 1, "val": 0, "test": 1}


async def test_overview_bad_json_is_absent_not_500(tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "eval_report.json").write_text("{not json", encoding="utf-8")
    async with _client(tmp_path) as c:
        r = await c.get("/api/classifier/overview")
    assert r.status_code == 200
    assert r.json()["reports"]["eval"]["present"] is False


async def test_classify_proxies_to_service(tmp_path):
    fake = FakeHttp({"results": [{"labels": ["尺码", "退换货"], "scores": {"尺码": 0.7}}]})
    app = FastAPI()
    app.include_router(create_classifier_router(
        _settings(), reports_dir=tmp_path / "r", dataset_dir=tmp_path / "d", client=fake))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        r = await c.post("/api/classifier/classify", json={"texts": ["买大了想退"]})
    assert r.status_code == 200
    assert r.json()["results"][0]["labels"] == ["尺码", "退换货"]
    assert fake.calls == [{"url": "http://127.0.0.1:8110/classify",
                           "json": {"texts": ["买大了想退"]}}]


async def test_classify_empty_texts_short_circuits(tmp_path):
    fake = FakeHttp({"results": []})
    app = FastAPI()
    app.include_router(create_classifier_router(
        _settings(), reports_dir=tmp_path / "r", dataset_dir=tmp_path / "d", client=fake))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        r = await c.post("/api/classifier/classify", json={"texts": []})
    assert r.json() == {"results": []}
    assert fake.calls == []


async def test_classify_service_down_is_503(tmp_path):
    app = FastAPI()
    app.include_router(create_classifier_router(
        _settings(), reports_dir=tmp_path / "r", dataset_dir=tmp_path / "d", client=DownHttp()))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        r = await c.post("/api/classifier/classify", json={"texts": ["买大了想退"]})
    assert r.status_code == 503
    assert "分类器服务不可用" in r.json()["detail"]


async def test_classify_uses_configured_url(tmp_path):
    fake = FakeHttp({"results": []})
    app = FastAPI()
    app.include_router(create_classifier_router(
        _settings(classifier_url="http://127.0.0.1:9999"),
        reports_dir=tmp_path / "r", dataset_dir=tmp_path / "d", client=fake))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://t") as c:
        await c.post("/api/classifier/classify", json={"texts": ["x"]})
    assert fake.calls[0]["url"] == "http://127.0.0.1:9999/classify"
