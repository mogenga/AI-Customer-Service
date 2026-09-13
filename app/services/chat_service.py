# app/services/chat_service.py
"""对话编排:取历史 → 裁剪 → LCEL 链流式 → 回写历史。

事件协议(dict,路由层转 SSE):
  {"type": "delta", "content": str}
异常路径:finally 中把「用户消息 + 已生成的部分回复」落历史后原样抛出,由路由层决定 502 / error 事件。
"""
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from app.prompts.chat import build_chat_prompt
from app.services.session_store import SessionStore
from app.services.trimmer import trim_history


class ChatService:
    def __init__(self, store: SessionStore, llm: BaseChatModel, token_budget: int) -> None:
        self.store = store
        self.chain = build_chat_prompt() | llm | StrOutputParser()
        self.token_budget = token_budget

    async def ensure_conversation(self, cid_hint: str | None, user_id: str) -> str:
        return await self.store.get_or_create(cid_hint, user_id)

    async def stream_reply(self, conversation_id: str, message: str) -> AsyncIterator[dict[str, Any]]:
        history = await self.store.get_history(conversation_id)
        trimmed = trim_history(history + [HumanMessage(content=message)], self.token_budget)
        history_msgs: list[BaseMessage] = trimmed[:-1]  # 最后一条是本轮输入,单独走 {input}

        parts: list[str] = []
        try:
            async for chunk in self.chain.astream({"history": history_msgs, "input": message}):
                if not chunk:  # 流末空 chunk 结束标记
                    continue
                parts.append(chunk)
                yield {"type": "delta", "content": chunk}
        finally:
            msgs: list[BaseMessage] = [HumanMessage(content=message)]
            if parts:
                msgs.append(AIMessage(content="".join(parts)))
            await self.store.append(conversation_id, msgs)
