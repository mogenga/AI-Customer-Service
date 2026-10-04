# app/api/routes_jobs.py
"""作业路由(ch04):POST 启动拿 job_id → 轮询 GET 收尾。前端只见作业名,任何命令片段都传不进来。"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core.jobs import JobBusyError, JobNotFound, JobRunner


def create_jobs_router(runner: JobRunner) -> APIRouter:
    router = APIRouter(prefix="/api/jobs")

    class JobStartIn(BaseModel):
        name: str
        params: dict = {}

    @router.post("")
    async def start_job(body: JobStartIn):
        """白名单启动:未知名 404(回显可用名单),串行冲突 409,成功回 job_id。"""
        try:
            job_id = await runner.start(body.name, body.params)
        except JobNotFound:
            raise HTTPException(404, f"未知作业: {body.name};可用: {runner.names()}")
        except JobBusyError as exc:
            raise HTTPException(409, str(exc))
        return {"job_id": job_id}

    @router.get("")
    async def list_jobs():
        """最近作业视图(新→旧,默认 20 条)。"""
        return runner.list_jobs()

    @router.get("/{job_id}")
    async def job_status(job_id: str):
        """轮询端点:状态 + 日志缓冲快照(deque 已列表化,可直接 JSON 回)。"""
        job = runner.get(job_id)
        if job is None:
            raise HTTPException(404, f"未知作业: {job_id}")
        return job

    return router
