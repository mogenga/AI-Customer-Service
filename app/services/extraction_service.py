# app/services/extraction_service.py —— Task 8 占位,Task 9 补全
from typing import Any


class ExtractionService:
    def __init__(self, llm=None, settings=None, override_runnable=None) -> None:
        self.runnable = override_runnable

    async def extract(self, text: str) -> Any:
        return await self.runnable.ainvoke(text)
