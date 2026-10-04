# app/tools/registry.py
"""工具注册与执行:参数 schema 校验、超时、重试、错误兜底。

核心不变式:execute 永不向编排层抛异常——任何失败都兜成错误 JSON 文本的 ToolMessage
(由模型向用户致歉),并把成败布尔返回给 SSE 状态帧。

ch04:per-tool 超时预算(timeouts 按工具名覆盖,未注册的名字回落 timeout_seconds)——
query_faq 现含改写 LLM+embed+hybrid+rerank 多个外呼,通用 5s 撑不住且重试会 ×3。
"""
import asyncio
import json
import logging
from collections.abc import Sequence

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

logger = logging.getLogger(__name__)


class ToolRegistry:
    def __init__(
        self,
        tools: Sequence[BaseTool],
        timeout_seconds: float = 5.0,
        max_retries: int = 2,
        retry_delay_seconds: float = 0.3,
        timeouts: dict[str, float] | None = None,   # 按工具名覆盖超时;缺省/未命中回落 timeout_seconds
    ) -> None:
        self._tools = {t.name: t for t in tools}
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds
        self.timeouts = timeouts

    def tool_names(self) -> list[str]:
        return list(self._tools)

    async def execute(self, tool_call: dict) -> tuple[ToolMessage, bool]:
        name = tool_call.get("name", "")
        call_id = tool_call.get("id") or ""     # provider 可能给 id=None(本地后端/ToolCallChunk 合并):兜成空串,ToolMessage 校验必炸
        args = tool_call.get("args") or {}

        tool = self._tools.get(name)
        if tool is None:
            logger.warning("模型申请了不存在的工具: %s", name)
            return self._error(call_id, "unknown_tool", f"工具 {name} 不存在"), False

        timeout = (self.timeouts or {}).get(name, self.timeout_seconds)
        err_code, err_detail = "tool_failed", ""
        for attempt in range(self.max_retries + 1):
            try:
                result = await asyncio.wait_for(tool.ainvoke(args), timeout=timeout)
                return ToolMessage(content=result if isinstance(result, str) else str(result), tool_call_id=call_id), True
            except ValidationError as exc:      # 参数 schema 校验失败(langchain-core 1.6 对非法入参重抛 pydantic ValidationError,进不了函数体):确定性错误,重试无意义
                return self._error(call_id, "invalid_args", f"{type(exc).__name__}: {exc}"), False
            except Exception as exc:            # asyncio.TimeoutError 也落这;可重试
                err_code, err_detail = "tool_failed", f"{type(exc).__name__}: {exc}"
            if attempt < self.max_retries:
                await asyncio.sleep(self.retry_delay_seconds)
        return self._error(call_id, err_code, err_detail), False

    @staticmethod
    def _error(call_id: str, code: str, detail: str) -> ToolMessage:
        return ToolMessage(
            content=json.dumps({"error": code, "detail": detail}, ensure_ascii=False),
            tool_call_id=call_id,
        )
