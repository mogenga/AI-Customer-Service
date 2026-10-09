# app/services/graph_service.py
"""GraphChatService——ch05 服务层桥:LangGraph 整机图(ch05 build_graph 产物)与既有
路由层调用面(ensure_conversation + stream_reply 产出事件 dict)之间的适配层。

职责四件:
  1. 每轮组装 toolkit(toolkit_builder(cid, message))与 config(thread_id + toolkit,
     另带 recursion_limit=50——T5 评审裁定:极端 ReAct 环逃逸时 LangGraph 抛
     GraphRecursionError,自然落入本类 finally 部分保存 + 路由层 error 事件,不专项处理);
  2. 重灌:进程重启后(checkpointer 对该 thread 空)从 store 取历史经 trim_history
     裁剪作 messages 种子,上下文不丢;checkpointer 已有状态(同进程续聊)则不重灌
     (图内状态即事实源,比 store 多含本轮之前的完整消息序列);
  3. 事件桥:astream(stream_mode="custom") 的 chunk 直取直 yield,不改写不加帧——
     done/meta/error 事件归路由层,service 层不重复发;
  4. 部分保存(ch01 契约):仅当流**未**正常走完(astream 中途抛/GeneratorExit/
     CancelledError)进 finally——已累计 delta 文本存 [Human, AIMessage(已流出文本)],
     delta 为空只存 [Human](用户消息不丢);正常走完时 log_turn 节点已落库,
     完成标志位挡住 finally,绝不重复追加。

astream 解包形态(Task 7 实测钉死):单字符串 stream_mode="custom" 下 chunk 即
writer 载荷本身(bare dict,无 {"type":"custom","data":…} 包装;该包装仅在 stream_mode
列表形态出现)。此处留一形状归一 `chunk.get("data", chunk)` 兜底未来 langgraph 升级
加包装(Task 7 报告建议):当前全部 writer 载荷无 "data" 键,不会误拆;形态漂移会被
test_events_yielded_verbatim / tests/test_graph_builder.py 的逐字段全等断言当场拦下。
"""
from collections.abc import AsyncIterator, Callable

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Overwrite

from app.core.config import Settings
from app.graph.state import Toolkit
from app.services.session_store import SessionStore
from app.services.trimmer import trim_history

# 极端环逃逸保护(T5 评审裁定):覆盖 5 步 ReAct 环 ×2 节点 + 头部节点绰绰有余
_RECURSION_LIMIT = 50


class GraphChatService:
    def __init__(self, graph: CompiledStateGraph, store: SessionStore, settings: Settings,
                 toolkit_builder: Callable[[str, str], Toolkit]) -> None:
        self.graph = graph
        self.store = store
        self.settings = settings
        self.toolkit_builder = toolkit_builder

    async def ensure_conversation(self, cid_hint: str | None, user_id: str) -> str:
        """透传 store:cid 产生语义收敛在存储层(ch01/ch02 契约,路由层调用面不变)。"""
        return await self.store.get_or_create(cid_hint, user_id)

    async def stream_reply(self, conversation_id: str, message: str) -> AsyncIterator[dict]:
        toolkit = self.toolkit_builder(conversation_id, message)
        config = {"recursion_limit": _RECURSION_LIMIT,
                  "configurable": {"thread_id": conversation_id, "toolkit": toolkit}}

        # 重灌:checkpointer 有该 thread 的状态 → 不重灌;空(重启后首轮)→ store
        # 历史裁剪作种子。trim_history 不含 system(store 历史只有对话消息),整列
        # 即种子;本轮 HumanMessage 追加其后(spec §10)。
        snapshot = await self.graph.aget_state(config)
        if snapshot.values.get("messages"):
            seed: list = []
        else:
            seed = list(trim_history(await self.store.get_history(conversation_id),
                                     self.settings.history_token_budget))

        chat_input = {
            "messages": [*seed, HumanMessage(content=message)],
            "user_message": message,
            "resolved_question": "",
            "intent": None,
            "route": None,
            "evidence": None,
            "evidence_ok": None,
            "evidence_pooled": None,
            "reply_text": None,
            "agent_steps": 0,
            "agent_tokens": 0,
            "suggested_actions": [],
            # turn_messages 是 operator.add 通道:裸 [] 清不掉跨轮残留(checkpointer 逐轮
            # 累加,第二轮起 log_turn 会把上一轮消息再落一遍库,store 历史 O(n²) 膨胀、
            # 违反零重复落库)。Overwrite 在 input 超步整键替换为 [](langgraph 1.2.11
            # BinaryOperatorAggregate 原生语义,实测两轮 store 恰好完整两轮)——与
            # agent_steps/agent_tokens「input 显式清零」裁定同旨,机制因 reducer 而异。
            "turn_messages": Overwrite(value=[]),
        }

        delta_parts: list[str] = []
        stream_completed = False
        try:
            async for chunk in self.graph.astream(chat_input, config, stream_mode="custom"):
                event = chunk.get("data", chunk) if isinstance(chunk, dict) else chunk
                if isinstance(event, dict) and event.get("type") == "delta":
                    delta_parts.append(event.get("content") or "")
                yield event
            stream_completed = True
        finally:
            # ch01 部分保存契约:仅异常/断连路径落库;正常走完 log_turn 已持久化
            # turn_messages(含 resolve_ctx 追加的本轮 HumanMessage),不得重复追加
            if not stream_completed:
                turn: list = [HumanMessage(content=message)]
                text = "".join(delta_parts)
                if text:
                    turn.append(AIMessage(content=text))
                await self.store.append(conversation_id, turn)
