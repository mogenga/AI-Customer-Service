# app/tools/audit.py
"""工具调用审计落库(ch08 T4):每次调用一条 INSERT,独立短会话,自身不吞异常。

不接 AsyncSession 而收 session_factory:审计与业务写库解耦,业务事务回滚/失败
不连坐审计行;吞异常交给统一执行引擎(那里才关心「审计失败不影响调用结果」)。
conversation_id 是字符串形态的脏输入(上下文透传),非数字串落 NULL 而非报错。
"""
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import ToolAuditLogORM

__all__ = ["ToolAuditRepo"]


class ToolAuditRepo:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def log(self, *, conversation_id: str | None, tool_call_id: str | None,
                  tool_name: str, tool_source: str, mcp_server: str | None,
                  arguments: dict | None, result_summary: str | None, status: str,
                  error_message: str | None, retry_count: int,
                  duration_ms: int | None) -> None:
        """单条 INSERT + commit;result_summary 截 500、error_message 截 512(text 列防爆)。"""
        # isdecimal 而非 isdigit:上标数字「²」过 isdigit 却过不了 int()(先例 routes_tickets)
        try:
            cid = int(conversation_id) if conversation_id and conversation_id.isdecimal() else None
        except (ValueError, AttributeError):  # 非字符串/极端数字串:归一为 NULL,审计不因脏 id 炸
            cid = None
        async with self.session_factory() as session:
            session.add(ToolAuditLogORM(
                conversation_id=cid,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tool_source=tool_source,
                mcp_server=mcp_server,
                arguments=arguments,
                result_summary=result_summary[:500] if result_summary is not None else None,
                status=status,
                error_message=error_message[:512] if error_message is not None else None,
                retry_count=retry_count,
                duration_ms=duration_ms,
            ))
            await session.commit()
