# tests/test_jobs_api.py
"""API 面:404(未知作业/未知 id)/409(串行冲突)/轮询(done·failed 收尾 + 日志)。

job_runner 显式注入 → 无论引擎形态都挂 /api/jobs(main 装配设计决定):API 用例统一走
InMemory 形态 + 注入 fake registry(全程不碰 DB);另两条装配钉子验证缺省形态的挂/不挂。
"""
import asyncio
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from app.core.config import Settings
from app.core.jobs import JobRunner
from app.main import create_app
from app.services.session_store import InMemorySessionStore
from tests.fakes import ScriptedChatModel
from tests.test_jobs_runner import _gate_job, boom, noop, sleeper


def _settings() -> Settings:
    return Settings(
        _env_file=None,  # 封闭化:防真实 .env 串味
        llm_base_url="https://api.deepseek.com",
        llm_api_key="sk-test",
        llm_model="deepseek-chat",
    )


def _registry(extra: dict | None = None) -> dict:
    """注入 runner 的 fake 注册表(平凡作业三件套 + 各用例可加料)。"""
    return {"noop": noop, "sleeper": sleeper, "boom": boom, **(extra or {})}


def _inmemory_app(registry: dict) -> FastAPI:
    """InMemory 形态(store 注入,不建引擎不碰 DB)+ 显式注入 runner。"""
    return create_app(
        _settings(),
        chat_model=ScriptedChatModel(pieces=["ok"]),
        store=InMemorySessionStore(),
        job_runner=JobRunner(registry),
    )


@asynccontextmanager
async def jobs_client(registry: dict):
    """httpx ASGITransport 同事件循环直挂 app(lifespan 不触发,引擎形态也不 ping)。"""
    transport = httpx.ASGITransport(app=_inmemory_app(registry))
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        yield http


async def poll(http: httpx.AsyncClient, job_id: str, timeout: float = 2.0) -> dict:
    """前端轮询形态的测试侧复刻:GET /api/jobs/{id} 到收尾,超时显式失败。"""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        job = (await http.get(f"/api/jobs/{job_id}")).json()
        if job["status"] in ("done", "failed"):
            return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"作业 {job_id} 未在 {timeout}s 内收尾")


async def test_post_returns_job_id_and_get_polls():
    async with jobs_client(_registry()) as http:
        r = await http.post("/api/jobs", json={"name": "noop", "params": {}})
        assert r.status_code == 200
        job_id = r.json()["job_id"]
        assert job_id.startswith("job-")
        job = await poll(http, job_id)
        assert job["status"] == "done"
        assert job["name"] == "noop" and job["error"] is None and job["finished_at"]
        assert "ok" in job["log"]  # 作业的 print 经轮询端点可见
        listed = (await http.get("/api/jobs")).json()  # 列表端点:最近作业视图
        assert [j["id"] for j in listed] == [job_id]


async def test_post_unknown_name_404():
    async with jobs_client(_registry()) as http:
        r = await http.post("/api/jobs", json={"name": "rm -rf /"})
        assert r.status_code == 404
        detail = r.json()["detail"]
        assert "未知作业" in detail and "rm -rf /" in detail
        assert "noop" in detail  # 可用名单回显(白名单可发现性)
        assert (await http.get("/api/jobs/job-999")).status_code == 404  # 未知 id 同款


async def test_post_when_busy_409():
    """长作业运行中再 POST → 409;第一个作业不受影响跑到收尾。"""
    gated, started, release = _gate_job()
    async with jobs_client(_registry({"gated": gated})) as http:
        first = (await http.post("/api/jobs", json={"name": "gated"})).json()["job_id"]
        await started.wait()  # 作业体已进入 → 串行锁必被占住
        busy = await http.post("/api/jobs", json={"name": "noop"})
        assert busy.status_code == 409
        assert "已有作业在跑" in busy.json()["detail"]
        release.set()
        assert (await poll(http, first))["status"] == "done"


async def test_failed_job_surfaces_over_api():
    """作业异常 → status=failed + error 摘要经轮询端点可见,进程不崩、路由照常服务。"""
    async with jobs_client(_registry()) as http:
        job_id = (await http.post("/api/jobs", json={"name": "boom"})).json()["job_id"]
        job = await poll(http, job_id)
        assert job["status"] == "failed"
        assert job["error"] == "ValueError: 炸了"
        assert any(line.startswith("[error]") for line in job["log"])


async def test_inmemory_form_without_runner_mounts_nothing():
    """InMemory 单测形态且未注入 runner → /api/jobs 不挂载(路由不存在,404)。"""
    app = create_app(
        _settings(),
        chat_model=ScriptedChatModel(pieces=["ok"]),
        store=InMemorySessionStore(),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        assert (await http.get("/api/jobs")).status_code == 404
        assert (await http.post("/api/jobs", json={"name": "noop"})).status_code == 404


async def test_default_production_form_mounts_kb_registry():
    """生产形态(自建引擎)缺省注册七个作业(T12 四 kb + T16 eval-rag + ch09 飞轮兜底
    + T12 ch09 eval-trend):路由在;未知名 404 回显可用名单——名单断言即注册钉子
    (不真启动作业,装配期零外呼)。"""
    app = create_app(_settings(), chat_model=ScriptedChatModel(pieces=["ok"]))
    assert isinstance(app.state.jobs, JobRunner)  # T12:runner 挂到 app.state.jobs
    assert sorted(app.state.jobs.names()) == [
        "build-knowledge", "eval-rag", "eval-trend", "flywheel-process", "mine-qa",
        "seed-conversations", "vectorize"]
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
        r = await http.post("/api/jobs", json={"name": "no-such-job"})
        assert r.status_code == 404
        detail = r.json()["detail"]
        for name in ("build-knowledge", "seed-conversations", "mine-qa", "vectorize",
                     "eval-rag", "flywheel-process", "eval-trend"):   # 作业已接通,在席断言
            assert name in detail
