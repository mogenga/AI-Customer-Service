# app/tools/ticketing.py
"""人工工单工具:建单并将会话置「已转人工」。"""
import json
from typing import Literal

from langchain_core.tools import tool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.conversations import ConversationRepo
from app.repositories.tickets import TicketRepo


def make_create_ticket(session_factory: async_sessionmaker[AsyncSession], conversation_id: int):
    @tool
    async def create_ticket(description: str, ticket_type: Literal["售后", "投诉", "咨询"]) -> str:
        """创建人工工单(转人工)。仅当客户明确要求建工单时调用。
        description 与 ticket_type 必须齐全,缺哪样就先追问客户补齐,绝不编造;
        调用后前端会弹工单预览卡,客户确认后才真正提交;客户取消则如实告知本次未建单,不要重复发起。
        Args:
          description: 问题/诉求描述,转述用户原话要点
          ticket_type: 工单类型:售后 / 投诉 / 咨询
        """
        async with session_factory() as session:
            ticket_no = await TicketRepo(session).create(conversation_id, description, ticket_type)
            await ConversationRepo(session).set_status(conversation_id, "已转人工")
        return json.dumps({"ticket_no": ticket_no, "status": "待处理",
                           "message": "工单已创建,人工客服会尽快联系您"}, ensure_ascii=False)

    return create_ticket
