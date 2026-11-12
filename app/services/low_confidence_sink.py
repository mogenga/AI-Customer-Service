# app/services/low_confidence_sink.py
"""落池通道注入面:检索闸(query_faq 工具内)与自评闸(图 agent 节点)共用。

best-effort 契约:入池失败只 warn 不抛——拒答主流程不能因旁路写库挂掉。
conversation_id 兼容三种形态:int 原样;DB 数字串转 int;InMemory 的 c- 前缀等其余形态落 NULL。
参数不接 None 工厂:唯一合法的 None 是消费方传 low_conf_sink=None(此时根本不构造 sink)。
original_question(ch04 G4)为 keyword-only 且默认 None:原 4 位置参调用形态原样不动,
检索闸传用户原话、自评闸可不传(其 raw_question 本就是原话)。
retrieved_chunks(ch09)同为 keyword-only:落池当轮召回片段快照,没走检索的入口不传 → NULL。
on_new(ch09)是构造期可选回调:插库成功后收到新行主键(飞轮据此触发),自身异常同样只 warn。
返回值(终审修复 I1):True = 行确已入库,False = 插入异常被吞——调用方可据此决定
是否对用户宣称「已入池」;吞错只 warn 的 best-effort 契约不变。
"""
import logging
from collections.abc import Callable

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.low_confidence import LowConfidenceRepo

__all__ = ["make_low_conf_sink"]

logger = logging.getLogger(__name__)


def make_low_conf_sink(session_factory: async_sessionmaker[AsyncSession],
                       *, on_new: Callable[[int], None] | None = None):
    async def sink(raw_question: str, source: str, reason: str,
                   conversation_id: int | str | None = None,
                   *, original_question: str | None = None,
                   retrieved_chunks: list[dict] | None = None) -> bool:
        try:
            cid: int | None = None
            if isinstance(conversation_id, int):
                cid = conversation_id
            elif isinstance(conversation_id, str) and conversation_id.isdecimal():
                # isdecimal 而非 isdigit:上标数字("²")过 isdigit 却过不了 int()(同 ConversationRepo 教训)
                cid = int(conversation_id)
            async with session_factory() as s:
                rid = await LowConfidenceRepo(s).insert(
                    conversation_id=cid, raw_question=raw_question,
                    source=source, reason=reason, original_question=original_question,
                    retrieved_chunks=retrieved_chunks,
                )
        except Exception as exc:    # noqa: BLE001 — best-effort 契约,见模块 docstring
            logger.warning("低置信度问题入池失败(不影响主流程) source=%s: %s", source, exc, exc_info=True)
            return False
        if on_new is not None:      # 行已入库;回调是旁路,失败只 warn,不能反噬调用方
            try:
                on_new(rid)
            except Exception as exc:    # noqa: BLE001 — 同 best-effort 契约
                logger.warning("低置信度入池回调失败(不影响主流程) row_id=%s: %s", rid, exc, exc_info=True)
        return True

    return sink
