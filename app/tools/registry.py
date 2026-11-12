# app/tools/registry.py
"""统一执行引擎:Schema 校验、权限门、超时/重试分诊、结果格式化、审计留痕。

核心不变式:execute 永不向编排层抛异常——任何失败都兜成错误 JSON 文本的 ToolMessage
(由模型向用户致歉),并把成败布尔返回给 SSE 状态帧。

ch04:per-tool 超时预算(timeouts 按工具名覆盖,未注册的名字回落 timeout_seconds)——
query_faq 现含改写 LLM+embed+hybrid+rerank 多个外呼,通用 5s 撑不住且重试会 ×3。

ch08:执行序 = 查工具 → 取 spec(缺省按 builtin/只读)→ 校验 Schema → 权限门(写且未
确认 → 拒绝,工具零调用)→ 超时/重试 → 格式化 → 审计一条终态。错误三分诊(D5):
参数不合法 invalid_args(不执行、不重试)、业务空结果(工具正常返回 {"error": ...})
算成功、真故障 tool_failed / timeout;只有暂时性故障(超时 / ConnectionError / OSError /
httpx.TransportError;anyio TaskGroup 包进 ExceptionGroup 的同类叶子递归判定)重试,
写操作恒 0 重试(超时未必没执行,重复执行比失败更糟)。
"""
import asyncio
import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable, Sequence

import httpx
import jsonschema
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from app.tools.catalog import ToolSpec

logger = logging.getLogger(__name__)

# 审计回调:关键字参数与 ToolAuditRepo.log 一一对应;同步/异步实现都接受(见 _audit)
ToolAuditHook = Callable[..., Awaitable[None]]

_AUDIT_STATUS = {"invalid_args": "校验拦下", "permission_denied": "权限拒绝",
                 "timeout": "超时", "tool_failed": "失败"}


def _describe_validation_error(error: jsonschema.ValidationError) -> str:
    """一条 jsonschema 错误 → 中文说明:字段路径 + 约束名 + 要求值。"""
    if error.validator == "required":
        missing = [k for k in error.validator_value if k not in (error.instance or {})]
        return f"{', '.join(missing)}: required 约束不满足——缺少必填字段"
    field = ".".join(str(p) for p in error.absolute_path) or "<root>"
    if error.validator == "enum":
        return f"{field}: enum 约束不满足——值 {error.instance!r} 不在允许取值 {error.validator_value!r} 中"
    if error.validator == "type":
        return f"{field}: type 约束不满足——值 {error.instance!r} 不是允许类型 {error.validator_value!r}"
    return f"{field}: {error.validator} 约束不满足——{error.message}"


def validate_args(spec: ToolSpec, args: dict) -> list[str]:
    """按 spec.parameters(JSON Schema,Draft 2020-12)校验参数;空表 = 合法。

    Task 7 的写工具预检复用同一口径;detail 逐字段中文,由 execute 拼进 invalid_args。
    Schema 本身坏掉(MCP 外部来源、坏引用)时不让异常穿出:归为不可校验并 WARN。
    """
    try:
        validator = jsonschema.Draft202012Validator(spec.parameters)
        return [_describe_validation_error(e) for e in validator.iter_errors(args)]
    except Exception as exc:        # 第三方 Schema 的引用解析失败等;execute 的永不抛出契约优先
        logger.warning("工具 %s 的参数 Schema 不可用: %s: %s", spec.name, type(exc).__name__, exc)
        return [f"<schema>: 参数 Schema 不可用——{type(exc).__name__}: {exc}"]


def _is_transient(exc: BaseException) -> bool:
    """暂时性故障才值得重试;参数/业务/其它异常重试无意义。

    anyio TaskGroup(MCP transport 的实跑路径)会把真故障包成 ExceptionGroup——
    必须递归看叶子,否则网络故障永远被当非暂时性、一次都不重试。
    """
    if isinstance(exc, BaseExceptionGroup):
        return any(_is_transient(e) for e in exc.exceptions)   # any([]) = False:空组安全
    return isinstance(exc, (asyncio.TimeoutError, ConnectionError, OSError, httpx.TransportError))


class ToolRegistry:
    def __init__(
        self,
        tools: Sequence[BaseTool],
        timeout_seconds: float = 5.0,
        max_retries: int = 2,
        retry_delay_seconds: float = 0.3,
        timeouts: dict[str, float] | None = None,   # 按工具名覆盖超时;缺省/未命中回落 timeout_seconds
        specs: dict[str, ToolSpec] | None = None,   # None/缺项 → 按 builtin 只读执行(旧行为不变)
        audit: ToolAuditHook | None = None,         # 每次 execute 终态一条;None = 不审计
    ) -> None:
        self._tools = {t.name: t for t in tools}
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds
        self.timeouts = timeouts
        self.specs = specs
        self.audit = audit

    def tool_names(self) -> list[str]:
        return list(self._tools)

    async def execute(self, tool_call: dict, *, conversation_id: str | None = None,
                      confirmed: bool = False,
                      trace_config: RunnableConfig | None = None) -> tuple[ToolMessage, bool]:
        started = time.monotonic()
        name = tool_call.get("name") or ""
        if not isinstance(name, str):
            name = str(name)            # 非字符串名(dict/list 不可哈希)会炸 _tools.get,归一为 str
        raw_id = tool_call.get("id")
        if isinstance(raw_id, str):
            call_id = raw_id
        elif isinstance(raw_id, (int, float)):
            call_id = str(raw_id)       # 与 ToolMessage 对 int/float 的强转同口径
        else:
            # id=None(本地后端/ToolCallChunk 合并)及 dict/list 等非标量:兜成空串。
            # ToolMessage 的 pydantic 只认 str/UUID/int/float,非标量会抛穿「永不抛出」
            call_id = ""
        args = tool_call.get("args") or {}

        tool = self._tools.get(name)
        if tool is None:
            logger.warning("模型申请了不存在的工具: %s", name)
            detail = f"工具 {name} 不存在"
            # 未知工具也是一次 execute:审计仍记一条终态(无 spec,来源按内置兜底)
            await self._audit({"conversation_id": conversation_id, "tool_call_id": call_id,
                               "tool_name": name, "tool_source": "builtin", "mcp_server": None,
                               "arguments": args},
                              status="失败", detail=detail,
                              retry_count=0, duration_ms=self._elapsed_ms(started))
            return self._error(call_id, "unknown_tool", detail), False

        spec = (self.specs or {}).get(name)
        kind = spec.kind if spec else "read"
        audit_common = {
            "conversation_id": conversation_id,
            "tool_call_id": call_id,
            "tool_name": name,
            "tool_source": spec.source if spec else "builtin",
            "mcp_server": spec.mcp_server if spec else None,
            "arguments": args,
        }

        if spec is not None:
            problems = validate_args(spec, args)
            if problems:
                detail = "；".join(problems)
                await self._audit(audit_common, status="校验拦下", detail=detail,
                                  retry_count=0, duration_ms=self._elapsed_ms(started))
                return self._error(call_id, "invalid_args", detail), False

        if kind == "write" and not confirmed:
            detail = f"写操作 {name} 需确认后执行(confirmed=True 才能调用)"
            await self._audit(audit_common, status="权限拒绝", detail=detail,
                              retry_count=0, duration_ms=self._elapsed_ms(started))
            return self._error(call_id, "permission_denied", detail), False

        timeout = (self.timeouts or {}).get(name, self.timeout_seconds)
        retries = 0 if kind == "write" else self.max_retries     # 写操作恒 0 重试
        code, detail = "tool_failed", ""
        attempt = 0
        for attempt in range(retries + 1):
            try:
                # ch09 T11:trace_config 在场才带 config——LangChain 回调把工具调用记成
                # 当前 trace 里的 tool span;None 走原调用路径(零行为变化)
                if trace_config is None:
                    result = await asyncio.wait_for(tool.ainvoke(args), timeout=timeout)
                else:
                    result = await asyncio.wait_for(tool.ainvoke(args, config=trace_config),
                                                    timeout=timeout)
                content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
                # 先构造 ToolMessage 再审计:构造若失败,下面各 except 记的是同一行终态,
                # 不会留下「成功」审计后再补记一条的重复行(每次 execute 恰一条审计)
                message = ToolMessage(content=content, tool_call_id=call_id)
            except ValidationError as exc:      # 无 spec 时由 langchain 的 pydantic 兜底(双保险);确定性错误,不重试
                detail = f"{type(exc).__name__}: {exc}"
                await self._audit(audit_common, status="校验拦下", detail=detail,
                                  retry_count=attempt, duration_ms=self._elapsed_ms(started))
                return self._error(call_id, "invalid_args", detail), False
            except asyncio.TimeoutError:        # 超时单独归类(审计「超时」)
                code, detail = "timeout", f"工具 {name} 执行超时({timeout}s)"
            except Exception as exc:            # 其余按暂时性/非暂时性分诊
                code, detail = "tool_failed", f"{type(exc).__name__}: {exc}"
                if not _is_transient(exc):
                    break
            else:
                await self._audit(audit_common, status="成功", detail=None,
                                  retry_count=attempt, duration_ms=self._elapsed_ms(started),
                                  result_summary=content)
                return message, True
            if attempt < retries:
                await asyncio.sleep(self.retry_delay_seconds)

        # retry_count 记实际重试次数(首次不算):非暂时性故障提前 break 时为已用次数
        await self._audit(audit_common, status=_AUDIT_STATUS[code], detail=detail,
                          retry_count=attempt, duration_ms=self._elapsed_ms(started))
        return self._error(call_id, code, detail), False

    async def _audit(self, common: dict, *, status: str, detail: str | None,
                     retry_count: int, duration_ms: int,
                     result_summary: str | None = None) -> None:
        """终态一条;审计失败只 WARN,绝不影响调用结果。

        回调既可以是 async(ToolAuditRepo.log),也可以是同步 fake:返回值可等待才 await。
        """
        if self.audit is None:
            return
        try:
            ret = self.audit(**common, status=status, result_summary=result_summary,
                             error_message=detail, retry_count=retry_count,
                             duration_ms=duration_ms)
            if inspect.isawaitable(ret):
                await ret
        except Exception:      # 审计是旁路:DB 不可达也不能拖垮工具调用
            logger.warning("工具审计写入失败(tool=%s, status=%s),已忽略",
                           common["tool_name"], status, exc_info=True)

    @staticmethod
    def _elapsed_ms(started: float) -> int:
        return int((time.monotonic() - started) * 1000)

    @staticmethod
    def _error(call_id: str, code: str, detail: str) -> ToolMessage:
        return ToolMessage(
            content=json.dumps({"error": code, "detail": detail}, ensure_ascii=False),
            tool_call_id=call_id,
        )
