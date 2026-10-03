# app/services/low_confidence_sink.py
"""落池通道注入面:检索闸(工具内)与自评闸(ChatService)共用。

best-effort 契约:入池失败只 warn 不抛——拒答主流程不能因旁路写库挂掉。
conversation_id 兼容两种形态:DB 数字串转 int;InMemory 的 c- 前缀 id 落 NULL。
"""
import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.low_confidence import LowConfidenceRepo

__all__ = ["make_low_conf_sink"]

logger = logging.getLogger(__name__)


def make_low_conf_sink(session_factory: async_sessionmaker[AsyncSession] | None):
    async def sink(raw_question: str, source: str, reason: str,
                   conversation_id: str | None = None) -> None:
        try:
            cid: int | None = None
            # isdecimal 而非 isdigit:上标数字("²")过 isdigit 却过不了 int()(同 ConversationRepo 教训)
            if conversation_id is not None and conversation_id.isdecimal():
                cid = int(conversation_id)
            async with session_factory() as s:
                await LowConfidenceRepo(s).insert(
                    conversation_id=cid, raw_question=raw_question,
                    source=source, reason=reason,
                )
        except Exception as exc:    # noqa: BLE001 — best-effort 契约,见模块 docstring
            logger.warning("低置信度问题入池失败(不影响主流程): %s", exc)

    return sink
