# app/services/chat_service.py
"""对话编排(ch02):DB 历史 → 组装消息 → bind_tools 流式(第一次)→ 有申请单则执行回灌 → 不绑工具流式收敛(第二次)。

事件协议(dict,路由层转 SSE):
  {"type": "delta", "content": str}
  {"type": "tool", "name": str, "status": "running"}
  {"type": "tool", "name": str, "status": "done", "ok": bool}
异常路径:finally 中把本轮产生的消息序列落历史后原样抛出,由路由层决定 502 / error 事件。
ch01 契约保留:中途异常也把已生成的部分文本落历史,不丢已说话的部分。
"""
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from app.prompts.chat import CUSTOMER_SERVICE_SYSTEM_PROMPT
from app.services.session_store import SessionStore
from app.services.trimmer import trim_history
from app.tools.registry import ToolRegistry


class ChatService:
    def __init__(
        self,
        store: SessionStore,
        llm: BaseChatModel,
        token_budget: int,
        tools_builder: Any = None,          # Callable[[str], list[BaseTool]];None → 无工具(纯 ch01 行为)
        tool_timeout_seconds: float = 5.0,
        tool_max_retries: int = 2,
        tool_retry_delay_seconds: float = 0.3,
    ) -> None:
        self.store = store
        self.llm = llm
        self.token_budget = token_budget
        self.tools_builder = tools_builder
        self.tool_timeout_seconds = tool_timeout_seconds
        self.tool_max_retries = tool_max_retries
        self.tool_retry_delay_seconds = tool_retry_delay_seconds

    async def ensure_conversation(self, cid_hint: str | None, user_id: str) -> str:
        return await self.store.get_or_create(cid_hint, user_id)

    async def stream_reply(self, conversation_id: str, message: str) -> AsyncIterator[dict[str, Any]]:
        history = await self.store.get_history(conversation_id)
        human = HumanMessage(content=message)
        trimmed = trim_history(history + [human], self.token_budget)
        history_msgs = trimmed[:-1]
        messages: list[BaseMessage] = [
            SystemMessage(content=CUSTOMER_SERVICE_SYSTEM_PROMPT),
            *history_msgs,
            human,
        ]
        turn: list[BaseMessage] = [human]
        first_parts: list[str] = []     # 第一次调用的正文(工具路径通常为空)
        second_parts: list[str] = []    # 第二次调用(最终回答)的正文
        first_saved = False             # 第一段正文是否已作为消息进 turn(防止 finally 重复)
        second_saved = False

        try:
            tools = self.tools_builder(conversation_id) if self.tools_builder else []
            caller = self.llm.bind_tools(tools) if tools else self.llm

            # ── 第一次调用:流式攒 chunk(有 tool_calls 的回答正文通常为空,delta 自然不吐)──
            first_acc: AIMessageChunk | None = None
            async for chunk in caller.astream(messages):
                if chunk.text:
                    first_parts.append(chunk.text)
                    yield {"type": "delta", "content": chunk.text}
                first_acc = chunk if first_acc is None else first_acc + chunk

            tool_calls = list(first_acc.tool_calls or []) if first_acc is not None else []
            if not tool_calls:
                if first_parts:
                    turn.append(AIMessage(content="".join(first_parts)))
                first_saved = True       # 即使为空也标记:没有可兜底的正文
                return

            # ── 执行工具:状态帧 + 回灌;错误兜底成文本,不中断对话 ──
            assistant = AIMessage(content="".join(first_parts), tool_calls=tool_calls)
            messages.append(assistant)
            turn.append(assistant)
            first_saved = True           # 正文已随 assistant 进 turn
            registry = ToolRegistry(tools, self.tool_timeout_seconds,
                                    self.tool_max_retries, self.tool_retry_delay_seconds)
            for tc in tool_calls:
                yield {"type": "tool", "name": tc["name"], "status": "running"}
                tmsg, ok = await registry.execute(tc)
                yield {"type": "tool", "name": tc["name"], "status": "done", "ok": ok}
                messages.append(tmsg)
                turn.append(tmsg)

            # ── 第二次调用:不绑工具,单轮强制收敛,流式出最终回答 ──
            async for chunk in self.llm.astream(messages):
                if chunk.text:
                    second_parts.append(chunk.text)
                    yield {"type": "delta", "content": chunk.text}
            if second_parts:
                turn.append(AIMessage(content="".join(second_parts)))
            second_saved = True
        finally:
            # ch01 部分保存契约:中途异常时,已生成的文本兜底入历史,不丢已说话的部分
            if not first_saved and first_parts:
                turn.append(AIMessage(content="".join(first_parts)))
            if not second_saved and second_parts:
                turn.append(AIMessage(content="".join(second_parts)))
            await self.store.append(conversation_id, turn)
