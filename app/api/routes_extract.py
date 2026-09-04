# app/api/routes_extract.py
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.services.extraction_service import ExtractionService


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, description="用户售后描述,非空")


def create_extract_router(extraction_service: ExtractionService, settings: Settings) -> APIRouter:
    router = APIRouter()

    @router.get("/api/health")
    async def health():
        return {"status": "ok", "model": settings.llm_model}

    @router.post("/api/extract")
    async def extract(req: ExtractRequest):
        try:
            # 注:chain.invoke 是同步阻塞上游 HTTP 调用,直接跑在事件循环上。
            # 本章单用户 curl demo 可接受;后续章节须换 anyio.to_thread.run_sync 下放线程池,
            # 否则会拖慢同一进程内并发的 /api/chat SSE 流。
            result = extraction_service.extract(req.text)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"结构化输出解析失败:{exc}") from exc
        # mode="json":python 模式会留下 Enum 成员,靠 str-Enum 巧合才能被 json 序列化;
        # 未来加非 str 的 Enum 字段会在付费 LLM 调用后 500,这里显式归一化。
        return JSONResponse(
            content=result.model_dump(mode="json"), headers={"Cache-Control": "no-store"}
        )

    return router
