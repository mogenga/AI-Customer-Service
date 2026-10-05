# app/services/chat_service.py
"""对话编排(ch02):DB 历史 → 组装消息 → bind_tools 流式(第一次)→ 有申请单则执行回灌 → 不绑工具流式收敛(第二次)。

事件协议(dict,路由层转 SSE):
  {"type": "delta", "content": str}
  {"type": "tool", "name": str, "status": "running"}
  {"type": "tool", "name": str, "status": "done", "ok": bool}
  {"type": "sources", "conversation_id": str, "items": list[dict]}  # ch04:query_faq 命中后转发证据全集(前端角标映射)
  {"type": "low_conf", "conversation_id": str, "source": "retrieval_low_conf"}
      # ch04 G3:检索闸拒答(已落池)补发,前端据此挂「已入池」轻提示
异常路径:finally 中把本轮产生的消息序列落历史后原样抛出,由路由层决定 502 / error 事件。
ch01 契约保留:中途异常也把已生成的部分文本落历史,不丢已说话的部分。

ch04:自评闸——最终回答正文以「【无法回答】」开头 → low_conf_sink(message,
"self_check", 拒答文本摘录, conversation_id, original_question=message) 落池
(自评闸 raw_question 本就是原话,original_question 同步带上,G4)。两条路径都检测
(T10 收口裁决:模型可能不调 query_faq 直接拒答):工具路径的第二次收敛、无工具早退的首答。
旁路动作:检测在流结束后(拒答文本已对用户完整流出),sink 自身 best-effort(T2 契约),
这里不包 try。per-tool 超时预算经 tool_timeouts 透传 ToolRegistry(query_faq 20s,
其余工具维持通用值)。
"""
import json
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from app.prompts.chat import CUSTOMER_SERVICE_SYSTEM_PROMPT
from app.services.session_store import SessionStore
from app.services.trimmer import trim_history
from app.tools.knowledge import _HINT_GATE   # 检索闸提示逐字同源(先例:evals 侧 import _REFUSAL_MARKER)
from app.tools.registry import ToolRegistry

_CANCELLED_RESULT = json.dumps({"error": "cancelled"}, ensure_ascii=False)

# 低置信度落池通道(make_low_conf_sink 产物):(raw_question, source, reason, conversation_id,
# *, original_question=None);Callable 表达不了 keyword-only 增参,G4 起用 Protocol 钉全签名
class LowConfSink(Protocol):
    async def __call__(self, raw_question: str, source: str, reason: str,
                       conversation_id: int | str | None = None,
                       *, original_question: str | None = None) -> None: ...

# 自评闸拒答标记(System Prompt 逐字约定,T8):正文以它开头 → 落池
_REFUSAL_MARKER = "【无法回答】"


def _orphan_tool_call_ids(turn: list[BaseMessage]) -> list[str]:
    """turn 里 AIMessage(tool_calls) 申请了、却没有对应 ToolMessage 的 call id。

    断连/异常落在工具环中段(状态帧已吐、工具结果尚未入 turn)就是这个形态;
    不补合成结果,下一轮把残缺序列回灌给上游会 400。
    """
    answered = {m.tool_call_id for m in turn if isinstance(m, ToolMessage)}
    orphans: list[str] = []
    for m in turn:
        if not isinstance(m, AIMessage):
            continue
        for tc in m.tool_calls or []:
            call_id = tc.get("id")
            if call_id and call_id not in answered and call_id not in orphans:
                orphans.append(call_id)
    return orphans


class ChatService:
    def __init__(
        self,
        store: SessionStore,
        llm: BaseChatModel,
        token_budget: int,
        # (conversation_id, 用户原话) 两个位置参;None → 无工具(纯 ch01 行为)
        tools_builder: Callable[[str, str], Sequence[BaseTool]] | None = None,
        tool_timeout_seconds: float = 5.0,
        tool_max_retries: int = 2,
        tool_retry_delay_seconds: float = 0.3,
        low_conf_sink: LowConfSink | None = None,       # ch04 自评闸落池;None = 不落池(ch01/单测形态)
        tool_timeouts: dict[str, float] | None = None,  # ch04 per-tool 超时预算,透传 ToolRegistry
    ) -> None:
        self.store = store
        self.llm = llm
        self.token_budget = token_budget
        self.tools_builder = tools_builder
        self.tool_timeout_seconds = tool_timeout_seconds
        self.tool_max_retries = tool_max_retries
        self.tool_retry_delay_seconds = tool_retry_delay_seconds
        self.low_conf_sink = low_conf_sink
        self.tool_timeouts = tool_timeouts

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
        first_recorded = False          # 第一段正文是否已作为消息进 turn(防止 finally 重复)
        second_recorded = False

        try:
            # 用户原话走第 2 位置参:build_tools 侧透传给检索闸,落池存 original_question(G4)
            tools = self.tools_builder(conversation_id, message) if self.tools_builder else []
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
                first_recorded = True       # 即使为空也标记:没有可兜底的正文
                # ch04 自评闸(T10 收口裁决):无工具早退路径同款检测——模型对商品咨询
                # 类问题可能不调 query_faq 直接拒答,闸若只钉工具路径池子会漏收问题
                text = "".join(first_parts)
                if text.startswith(_REFUSAL_MARKER) and self.low_conf_sink is not None:
                    await self.low_conf_sink(message, "self_check", text[:200], conversation_id,
                                             original_question=message)
                return

            # ── 执行工具:状态帧 + 回灌;错误兜底成文本,不中断对话 ──
            assistant = AIMessage(content="".join(first_parts), tool_calls=tool_calls)
            messages.append(assistant)
            turn.append(assistant)
            first_recorded = True           # 正文已随 assistant 进 turn
            registry = ToolRegistry(tools, self.tool_timeout_seconds,
                                    self.tool_max_retries, self.tool_retry_delay_seconds,
                                    timeouts=self.tool_timeouts)
            for tc in tool_calls:
                yield {"type": "tool", "name": tc["name"], "status": "running"}
                tmsg, ok = await registry.execute(tc)
                yield {"type": "tool", "name": tc["name"], "status": "done", "ok": ok}
                # ch04 sources 事件:query_faq 命中时把证据全集原样转发(spec §6 事件形态;
                # 路由 meta 帧已带 cid,这里自带是省得前端做关联)。
                # ch04 G3 low_conf 事件:results=[] 且 hint 恰为检索闸文案(_HINT_GATE,与
                # 工具逐字同源)→ 池已记录、补发信号让前端挂轻提示(自评闸 marker 常缺席:
                # 模型走自然语言婉拒时前端原本无从得知)。空关键词 _HINT_MISS 未落池、
                # ok=False 工具失败,两者都不发。坏形 JSON 静默跳过——内容永远是我们自己
                # 拼的,防御而已
                if tc["name"] == "query_faq" and ok:
                    try:
                        payload = json.loads(tmsg.content)
                        items = payload["results"]
                        if items:
                            yield {"type": "sources",
                                   "conversation_id": conversation_id, "items": items}
                        elif payload.get("hint") == _HINT_GATE:
                            yield {"type": "low_conf", "conversation_id": conversation_id,
                                   "source": "retrieval_low_conf"}
                    except Exception:   # noqa: BLE001 — 防御分支,见上
                        pass
                messages.append(tmsg)
                turn.append(tmsg)

            # ── 第二次调用:不绑工具,单轮强制收敛,流式出最终回答 ──
            async for chunk in self.llm.astream(messages):
                if chunk.text:
                    second_parts.append(chunk.text)
                    yield {"type": "delta", "content": chunk.text}
            if second_parts:
                turn.append(AIMessage(content="".join(second_parts)))
            second_recorded = True
            # ch04 自评闸(spec §6):拒答标记在流结束后检测——拒答文本对用户完整可见,
            # 落池是旁路动作不截断流。sink 自身 best-effort(T2 契约),这里不再包 try;
            # 位于正常路径第二次流之后:中途异常时不判定(部分文本不构成拒答)
            text = "".join(second_parts)
            if text.startswith(_REFUSAL_MARKER) and self.low_conf_sink is not None:
                await self.low_conf_sink(message, "self_check", text[:200], conversation_id,
                                         original_question=message)
        finally:
            # ch01 部分保存契约:中途异常时,已生成的文本兜底入历史,不丢已说话的部分
            if not first_recorded and first_parts:
                turn.append(AIMessage(content="".join(first_parts)))
            if not second_recorded and second_parts:
                turn.append(AIMessage(content="".join(second_parts)))
            # 孤儿修复:申请单没有回灌结果时补合成 ToolMessage,落库序列永远是合法回灌协议
            for call_id in _orphan_tool_call_ids(turn):
                turn.append(ToolMessage(content=_CANCELLED_RESULT, tool_call_id=call_id))
            await self.store.append(conversation_id, turn)
