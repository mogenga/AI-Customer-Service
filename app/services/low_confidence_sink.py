# app/services/low_confidence_sink.py
"""落池通道注入面:检索闸(query_faq 工具内)与自评闸(图 agent 节点)共用。

best-effort 契约:入池失败只 warn 不抛——拒答主流程不能因旁路写库挂掉。
conversation_id 兼容三种形态:int 原样;DB 数字串转 int;InMemory 的 c- 前缀等其余形态落 NULL。
参数不接 None 工厂:唯一合法的 None 是消费方传 low_conf_sink=None(此时根本不构造 sink)。
original_question(ch04 G4)为 keyword-only 且默认 None:原 4 位置参调用形态原样不动,
检索闸传用户原话、自评闸可不传(其 raw_question 本就是原话)。
"""
import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.low_confidence import LowConfidenceRepo

__all__ = ["make_low_conf_sink"]

logger = logging.getLogger(__name__)


def make_low_conf_sink(session_factory: async_sessionmaker[AsyncSession]):
    async def sink(raw_question: str, source: str, reason: str,
                   conversation_id: int | str | None = None,
                   *, original_question: str | None = None) -> None:
        try:
            cid: int | None = None
            if isinstance(conversation_id, int):
                cid = conversation_id
            elif isinstance(conversation_id, str) and conversation_id.isdecimal():
                # isdecimal 而非 isdigit:上标数字("²")过 isdigit 却过不了 int()(同 ConversationRepo 教训)
                cid = int(conversation_id)
            async with session_factory() as s:
                await LowConfidenceRepo(s).insert(
                    conversation_id=cid, raw_question=raw_question,
                    source=source, reason=reason, original_question=original_question,
                )
        except Exception as exc:    # noqa: BLE001 — best-effort 契约,见模块 docstring
            logger.warning("低置信度问题入池失败(不影响主流程) source=%s: %s", source, exc, exc_info=True)

    return sink
