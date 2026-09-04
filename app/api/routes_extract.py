# app/api/routes_extract.py —— Task 8 占位,Task 9 补全
from fastapi import APIRouter


def create_extract_router(extraction_service, settings) -> APIRouter:
    router = APIRouter()

    @router.get("/api/health")
    async def health():
        return {"status": "ok", "model": settings.llm_model}

    return router
