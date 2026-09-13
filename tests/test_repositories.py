# tests/test_repositories.py
"""仓库层集成测试:真 MySQL。先 docker compose up -d。

faq 表在 DDL 里不带测试数据,这里用 faq_seeded fixture 现场造两条(一条含「退货」、
一条不含),用例结束按主键精准清理,不污染 T13 之后要灌的正式数据。
"""
import re
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from sqlalchemy import delete

pytestmark = pytest.mark.integration

from app.db.models import ConversationORM, FaqORM
from app.repositories.conversations import ConversationRepo
from app.repositories.faqs import FaqRepo
from app.repositories.messages import MessageRepo
from app.repositories.tickets import TicketRepo


@pytest.fixture
async def faq_seeded(session_factory):
    """两条种子:一条 question 含「退货」,一条不含;结束后只删自己插入的行。"""
    rows = [
        FaqORM(question="退货政策是什么?签收后还能退吗?", answer="7 天无理由", category="售后"),
        FaqORM(question="发票怎么开?", answer="结算页选择电子发票", category="支付"),
    ]
    async with session_factory() as s:
        s.add_all(rows)
        await s.commit()
        ids = [r.id for r in rows]
        yield
        await s.execute(delete(FaqORM).where(FaqORM.id.in_(ids)))
        await s.commit()


async def test_conversation_get_or_create_idempotent(session_factory):
    async with session_factory() as session:
        repo = ConversationRepo(session)
        cid1 = await repo.get_or_create(None, f"u-{uuid.uuid4().hex[:6]}")
        cid2 = await repo.get_or_create(str(cid1), "anyone")
        assert cid1 == cid2                      # 已存在 → 原样返回
        assert await repo.get_or_create("not-a-number", "u") != cid1


async def test_conversation_set_status(session_factory):
    async with session_factory() as session:
        repo = ConversationRepo(session)
        cid = await repo.get_or_create(None, "u-status")
        await repo.set_status(cid, "已转人工")
        row = await session.get(ConversationORM, cid)
        assert row.status == "已转人工"


async def test_message_append_and_history_with_tools(session_factory):
    async with session_factory() as session:
        cid = await ConversationRepo(session).get_or_create(None, "u-msg")
        msgs = [
            HumanMessage(content="订单 1001 到哪了"),
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "query_logistics", "args": {"order_id": "1001"}}]),
            ToolMessage(content='{"carrier": "顺丰"}', tool_call_id="c1"),
            AIMessage(content="已发货"),
        ]
        await MessageRepo(session).append(cid, msgs)
        history = await MessageRepo(session).get_history(cid)
        assert history == msgs


@pytest.mark.usefixtures("faq_seeded")
async def test_faq_search_like_hits_and_escapes(session_factory):
    async with session_factory() as session:
        repo = FaqRepo(session)
        hits = await repo.search_like("退货")
        assert len(hits) >= 1 and "退" in hits[0].question
        assert await repo.search_like("") == []
        # 转义:把 % 当字面量查,种子数据不含「%%」→ 必须 0 命中(不转义则会全表命中)
        assert await repo.search_like("%%") == []
        # _ 与 \ 同样走 ESCAPE 子句,种子数据无这些字面序列 → 0 命中
        assert await repo.search_like("退_货") == []
        assert await repo.search_like("退\\货") == []


@pytest.mark.usefixtures("faq_seeded")
async def test_faq_yunfei_deliberately_misses(session_factory):
    """验收 3:测试数据刻意不含「邮费/运费」,LIKE 必须 0 命中(漏召回是预期)。"""
    async with session_factory() as session:
        repo = FaqRepo(session)
        assert await repo.search_like("邮费") == []
        assert await repo.search_like("运费") == []


async def test_ticket_create_increments_daily_seq(session_factory):
    async with session_factory() as session:
        crepo = ConversationRepo(session)
        trepo = TicketRepo(session)
        cid = await crepo.get_or_create(None, "u-ticket")
        no1 = await trepo.create(cid, "测试工单一", "售后")
        no2 = await trepo.create(cid, "测试工单二", "投诉")
        assert re.fullmatch(r"T\d{8}\d{3}", no1)
        assert int(no2[-3:]) == int(no1[-3:]) + 1
        await crepo.set_status(cid, "已转人工")
