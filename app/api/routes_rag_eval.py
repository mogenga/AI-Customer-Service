# app/api/routes_rag_eval.py
"""评估报告与编造个案台账路由(ch04 T17):报告只读产物;台账分页/页签过滤 + 人工处置。

报告只读不变量:data/rag_eval.json 是唯一真相(评估脚本写),本路由原样透出
load_rag_eval 的返回(present 包装),任何指标不在 web 层重算——页面缺报告时拿
hint 引导「去跑一次」,半份产物(generation=null)照样 present=true 由页面判。

注入面设计决定(本任务唯一的注入面):artifact_path 由工厂参数注入。生产形态用
默认 RAG_EVAL_PATH(真文件,路径相对 CWD,仓库根启动约定);测试传 tmp_path
预置/缺席产物——不注入则「缺失」用例没法做,开发机上真文件常在。settings 参数
与 create_kb_router 同形(装配对称),当前不取用。
"""
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core.artifact import RAG_EVAL_PATH, load_rag_eval
from app.repositories.faith_cases import FaithCasesRepo


def _iso(dt) -> str | None:
    """DATETIME 秒级精度,isoformat 不带微秒尾巴;None(None 列)原样过。"""
    return dt.isoformat(timespec="seconds") if dt is not None else None


def _case_out(row) -> dict:
    """FaithCaseORM 行 → dict(T18 页面要展示的形态);datetime 秒级 isoformat,
    citations JSON 原样透传(None 即 None)。"""
    return {
        "id": row.id, "eval_id": row.eval_id, "bucket": row.bucket, "query": row.query,
        "strategy": row.strategy, "answer": row.answer, "reason": row.reason,
        "citations": row.citations, "judge_model": row.judge_model, "status": row.status,
        "seen_count": row.seen_count, "resolution": row.resolution,
        "first_seen_at": _iso(row.first_seen_at),
        "last_seen_at": _iso(row.last_seen_at),
        "resolved_at": _iso(row.resolved_at),
    }


def create_rag_eval_router(session_factory, settings, artifact_path: Path = RAG_EVAL_PATH) -> APIRouter:
    router = APIRouter(prefix="/api/rag-eval")

    @router.get("")
    async def report():
        """评估报告:load_rag_eval 原样透出,只读;任何指标不在 web 层重算(不变量)。"""
        return load_rag_eval(artifact_path)

    # ── 编造个案台账(faith_cases)──
    @router.get("/faith-cases")
    async def faith_cases(status: str | None = None, page: int = 1, page_size: int = 10):
        """分页列表(默认 last_seen_at 倒序)+ 满足条件的总数 + 台账累计 stats。

        page/page_size 双侧夹紧在 API 层:负值会编出 LIMIT -10,-5 → MySQL 1064 → 500
        (T3 评审修正),上限 50 防一页拖全表;响应回显夹紧后的有效值(前端翻页以此为准)。
        """
        page, page_size = max(page, 1), max(1, min(page_size, 50))
        async with session_factory() as s:
            repo = FaithCasesRepo(s)
            rows, total = await repo.list_page(status=status, page=page, page_size=page_size)
            stats = await repo.stats()
        return {"total": total, "page": page, "page_size": page_size, "stats": stats,
                "items": [_case_out(r) for r in rows]}

    class ResolveIn(BaseModel):
        status: Literal["已解决", "无需解决"]
        resolution: str

    @router.post("/faith-cases/{case_id}/resolve")
    async def resolve(case_id: int, body: ResolveIn):
        """人工处置:标已解决/无需解决并留说明;留痕是硬要求,空串/纯空白都 422(strip 后判)。"""
        resolution = body.resolution.strip()
        if not resolution:
            raise HTTPException(
                422, "处置说明必填:标已解决要写清怎么解决的,标无需解决要写清为什么不用改")
        async with session_factory() as s:
            ok = await FaithCasesRepo(s).set_resolution(case_id, body.status, resolution)
        if not ok:
            raise HTTPException(404, f"未知个案: {case_id}")
        return {"ok": True}

    return router
