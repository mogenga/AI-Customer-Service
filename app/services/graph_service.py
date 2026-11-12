# app/services/graph_service.py
"""GraphChatService——ch05 服务层桥:LangGraph 整机图(ch05 build_graph 产物)与既有
路由层调用面(ensure_conversation + stream_reply 产出事件 dict)之间的适配层。

职责五件:
  1. 每轮组装 toolkit(await toolkit_builder(cid, message);builder 是协程——ch08 起
     工具清单含 MCP 每轮现拉)与 config(thread_id + toolkit,
     另带 recursion_limit=50——T5 评审裁定:极端 ReAct 环逃逸时 LangGraph 抛
     GraphRecursionError,自然落入本类 finally 部分保存 + 路由层 error 事件,不专项处理);
  2. 重灌:进程重启后(checkpointer 对该 thread 空)从 store 取完整历史作 messages
     种子,上下文不丢(ch07 起不再裁剪——checkpoint = 事实源全量,窗口内裁剪/分层归
     图首站 assemble_ctx);checkpointer 已有状态(同进程续聊)则不重灌(图内状态即
     事实源,比 store 多含本轮之前的完整消息序列);
  3. 待定中断丢弃(ch06,spec §6.2):发新消息时该 thread 还挂在订单卡片中断上
     (用户放弃选单)→ 删 checkpointer 的 thread 状态后按新轮处理(checkpoint 清空 →
     重灌判定自然接管);checkpointer 不支持 adelete_thread 只 warn 不炸;
  4. 事件桥(ch06 起双流):astream(stream_mode=["custom","updates"])——custom 流
     chunk 直取直 yield,不改写不加帧;updates 流只认 __interrupt__:取首个 Interrupt
     的 value 按 type 分派翻译(spec §6.1:服务层翻译,节点不发卡片)——"order_options"
     出订单卡片帧,"ticket_preview" 出工单预览帧(ch08),未知/缺失类型只 WARN 不发帧;
     无论哪种都标记暂停(线程确实挂起),其余节点增量一律不透传;done/meta/error 事件
     归路由层,service 层不重复发;
  5. 部分保存(ch01 契约):仅 stream_reply 且流**未**正常走完且**未暂停**才进
     finally——已累计 delta 文本存 [Human, AIMessage(已流出文本)],delta 为空只存
     [Human](用户消息不丢);暂停轮(interrupt 挂起)是「挂起」不是「结束」,不落
     任何部分保存(resume 走完后由 log_turn 落整轮);正常走完时 log_turn 节点已落库,
     完成标志位挡住 finally,绝不重复追加。stream_resume 零部分保存:checkpoint 消息
     齐全,异常路径保持既有语义直接上抛。

放弃预览补审计(ch08 Review Focus 1):挂起中发新消息丢弃 pending 写调用时,删 thread
前按「权限拒绝」补一条审计(error_message="用户放弃确认")——被弃的 create_ticket 从未
执行,若不记,确认流上就出现「静默消失」的调用。审计依赖经 __init__ 可选注入
(audit_repo=None → 不审计),写失败只 WARN,绝不拦住 thread 删除(spec D6:审计是旁路)。

astream 解包形态(Task 7/10 实测钉死):单字符串 stream_mode="custom" 下 chunk 即
writer 载荷本身(bare dict,无 {"type":"custom","data":…} 包装);列表形态下 chunk 是
(mode, payload) 元组,payload 同样是裸 dict(tests/test_graph_builder.py 的 cancel
用例与 __interrupt__ 用例双实测)。custom 载荷留一形状归一 `chunk.get("data", chunk)`
兜底未来 langgraph 升级加包装(Task 7 报告建议):当前全部 writer 载荷无 "data" 键,
不会误拆;形态漂移会被 test_events_yielded_verbatim / tests/test_graph_builder.py 的
逐字段全等断言当场拦下。
"""
import logging
from collections.abc import AsyncIterator, Awaitable, Callable

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Overwrite, StateSnapshot

from app.core.config import Settings
from app.graph.nodes.agent import TICKET_PREVIEW_TYPE
from app.graph.state import Toolkit
from app.services.session_store import SessionStore
from app.tools.audit import ToolAuditRepo

logger = logging.getLogger(__name__)

# 极端环逃逸保护(T5 评审裁定):覆盖 5 步 ReAct 环 ×2 节点 + 头部节点绰绰有余
_RECURSION_LIMIT = 50

# interrupt value 的 type 键分派值:订单卡片(ch06,after_sales 节点)与工单预览
# (ch08,常量从节点导出,防两处字符串漂移)
_ORDER_OPTIONS_TYPE = "order_options"


class NoPendingInterruptError(Exception):
    """stream_resume 时该 thread 没有待定中断(订单卡片已失效,须重新提问;
    路由层映射 409,spec §6.2)。"""


class GraphChatService:
    def __init__(self, graph: CompiledStateGraph, store: SessionStore, settings: Settings,
                 toolkit_builder: Callable[[str, str], Awaitable[Toolkit]],
                 audit_repo: ToolAuditRepo | None = None) -> None:
        self.graph = graph
        self.store = store
        self.settings = settings
        self.toolkit_builder = toolkit_builder
        # 审计仓储(Task 8):放弃确认时补「权限拒绝」一条;None = 不审计(既有单测形态)
        self.audit_repo = audit_repo

    async def ensure_conversation(self, cid_hint: str | None, user_id: str) -> str:
        """透传 store:cid 产生语义收敛在存储层(ch01/ch02 契约,路由层调用面不变)。"""
        return await self.store.get_or_create(cid_hint, user_id)

    def _config(self, conversation_id: str, toolkit: Toolkit) -> dict:
        """每轮 config:thread_id + toolkit + recursion_limit(stream_reply/resume 同款)。

        ch09 观测(D5):run_name="chat-turn" 让每轮在 Langfuse 各成一条 trace;
        metadata.langfuse_session_id 是 handler 只在根 run 解析的键——同一会话多轮
        按 session 串起。未挂回调时这两键对 LangGraph 无害。"""
        return {"recursion_limit": _RECURSION_LIMIT,
                "run_name": "chat-turn",
                "metadata": {"langfuse_session_id": conversation_id},
                "configurable": {"thread_id": conversation_id, "toolkit": toolkit}}

    async def _discard_pending_interrupt(self, conversation_id: str,
                                         snapshot: StateSnapshot) -> None:
        """用户放弃选单(spec §6.2):删 checkpointer 的 thread 状态,待定中断随
        checkpoint 一并消失;调用方紧接重取 snapshot,checkpoint 空 → 重灌判定接管,
        被弃轮的 human 消息(只存在于 checkpoint)随之不落库。checkpointer 不支持
        adelete_thread(自研实现可能缺)→ 只 warn 不炸,不为 can't-happen 路径堆防御。

        ch08 Review Focus 1:被弃的若是待确认写调用(pending_write_tool_call),删前按
        「权限拒绝」补一条审计——该写调用从未执行,不记就成为确认流上静默消失的调用。
        snapshot 由调用方传入(stream_reply 已取,不重复 aget_state)。审计写失败只
        WARN,绝不拦住删除(spec D6:审计是旁路)。"""
        pending = snapshot.values.get("pending_write_tool_call")
        if pending:
            await self._audit_abandoned_write(conversation_id, pending)

        deleter = getattr(getattr(self.graph, "checkpointer", None), "adelete_thread", None)
        if deleter is None:
            logger.warning("[service] pending interrupt kept (checkpointer cannot delete) "
                           "thread=%s", conversation_id)
            return
        await deleter(conversation_id)
        logger.info("[service] pending interrupt discarded thread=%s", conversation_id)

    async def _audit_abandoned_write(self, conversation_id: str, pending: dict) -> None:
        """放弃预览的「权限拒绝」审计(与引擎 permission_denied 同一状态语义);写工具
        一律内置插件 → tool_source="builtin"、mcp_server=None。失败只 WARN。"""
        if self.audit_repo is None:
            return
        try:
            await self.audit_repo.log(
                conversation_id=conversation_id,
                tool_call_id=pending.get("id"),
                tool_name=pending.get("name") or "",
                tool_source="builtin",
                mcp_server=None,
                arguments=pending.get("args"),
                result_summary=None,
                status="权限拒绝",
                error_message="用户放弃确认",
                retry_count=0,
                duration_ms=None,
            )
        except Exception:      # noqa: BLE001 — 审计是旁路,DB 不可达也不能拦住 thread 删除
            logger.warning("[service] 放弃确认审计写入失败(thread=%s),已忽略",
                           conversation_id, exc_info=True)

    @staticmethod
    def _interrupt_frame(value: dict, conversation_id: str) -> dict | None:
        """中断 value → SSE 帧(按 type 分派);未知/缺失 type 返回 None(不发帧)。

        帧形状即路由层/前端契约:"order_options" 沿用 ch06 语义(items 原样),
        "ticket_preview" 起 ch08(ticket_type/description 原样,缺省 None)。
        """
        kind = value.get("type")
        if kind == _ORDER_OPTIONS_TYPE:
            return {"type": "order_options", "conversation_id": conversation_id,
                    "items": list(value.get("items") or [])}
        if kind == TICKET_PREVIEW_TYPE:
            return {"type": "ticket_preview", "conversation_id": conversation_id,
                    "ticket_type": value.get("ticket_type"),
                    "description": value.get("description")}
        logger.warning("[service] 未知中断类型 %r,不发事件(thread=%s)",
                       kind, conversation_id)
        return None

    async def stream_reply(self, conversation_id: str, message: str) -> AsyncIterator[dict]:
        toolkit = await self.toolkit_builder(conversation_id, message)
        config = self._config(conversation_id, toolkit)

        # 待定中断丢弃(ch06):上一轮还挂在订单卡片上,用户发了新消息 = 放弃选单。
        # 删完重取 snapshot:checkpoint 已清 → 下面的重灌判定自然接管(暂停轮没落过
        # 库,store 为空 → 全新轮起步,不背被弃轮的旧上下文)。
        snapshot = await self.graph.aget_state(config)
        if snapshot.interrupts:
            await self._discard_pending_interrupt(conversation_id, snapshot)
            snapshot = await self.graph.aget_state(config)

        # 重灌:checkpointer 有该 thread 的状态 → 不重灌;空(重启后首轮)→ store
        # 完整历史作种子(ch07 起不再 3000 截断:checkpoint = 事实源全量,窗口内
        # 裁剪/分层归图首站 assemble_ctx)。store 历史不含 system,整列即种子;本轮
        # HumanMessage 追加其后(spec §10)。
        if snapshot.values.get("messages"):
            seed: list = []
        else:
            seed = list(await self.store.get_history(conversation_id))

        chat_input = {
            "messages": [*seed, HumanMessage(content=message)],
            "user_message": message,
            "resolved_question": "",
            "intent": None,
            "intent_confidence": None,
            "route": None,
            "evidence": None,
            "evidence_ok": None,
            "evidence_pooled": None,
            # ch09 图级证据置信度(state 扩到 25 键):初值 None = 本轮尚未到闸;
            # 闸会按三分支整键覆盖,空证据轮保持 None
            "evidence_confidence": None,
            "reply_text": None,
            "agent_steps": 0,
            "agent_tokens": 0,
            "suggested_actions": [],
            # ch06 售后七键(state 扩到 20 键,服务层每轮显式给全):None 初值是
            # 「本轮尚未走到」的事实;expanded_queries 无 reducer,给 [] 不给 None
            "after_sales_scope": None,
            "order_id": None,
            "order_data": None,
            "order_lookup_ok": None,
            "expanded_queries": [],
            "after_sales_cancelled": None,
            # ch07 ctx 三键(state 扩到 23 键):初值给全由 assemble_ctx 首站在图内
            # 整键覆盖(ctx_store None 的 InMemory 形态=空 snapshot 全量层 1)
            "ctx_summary": "",
            "model_history": [],
            "ctx_meta": {},
            # ch08 写工具确认流(state 扩到 24 键):暂存位每轮清零,待确认写调用只活在
            # 挂起那一轮的 checkpoint 里(确认/取消后节点置 None)
            "pending_write_tool_call": None,
            # turn_messages 是 operator.add 通道:裸 [] 清不掉跨轮残留(checkpointer 逐轮
            # 累加,第二轮起 log_turn 会把上一轮消息再落一遍库,store 历史 O(n²) 膨胀、
            # 违反零重复落库)。Overwrite 在 input 超步整键替换为 [](langgraph 1.2.11
            # BinaryOperatorAggregate 原生语义,实测两轮 store 恰好完整两轮)——与
            # agent_steps/agent_tokens「input 显式清零」裁定同旨,机制因 reducer 而异。
            "turn_messages": Overwrite(value=[]),
        }

        async for event in self._stream_events(chat_input, config, conversation_id,
                                               partial_save_message=message):
            yield event

    async def stream_resume(self, conversation_id: str, payload: dict) -> AsyncIterator[dict]:
        """订单卡片 resume(spec §6.2):Command(resume=payload) 从挂起点续跑。

        该 thread 无待定中断(卡片已失效/全新 thread)→ NoPendingInterruptError。
        不重灌不组 chat_input:checkpoint 里上下文齐全,resume 的 payload 不进图状态
        (spec:resume 请求的 message 仅前端展示);续跑完成由 log_turn 落整轮,
        异常路径零部分保存(消息已在 checkpoint,不重复兜底)。
        """
        toolkit = await self.toolkit_builder(conversation_id, "")
        config = self._config(conversation_id, toolkit)

        snapshot = await self.graph.aget_state(config)
        if not snapshot.interrupts:
            raise NoPendingInterruptError("订单选择已失效,请重新提问")

        async for event in self._stream_events(Command(resume=payload), config,
                                               conversation_id, partial_save_message=None):
            yield event

    async def _stream_events(self, graph_input: dict | Command, config: dict,
                             conversation_id: str, *,
                             partial_save_message: str | None) -> AsyncIterator[dict]:
        """共用事件泵(custom+updates 双流):custom 流直取直 yield;updates 流只认
        __interrupt__——取首个 Interrupt 的 value 按 type 分派翻译成 SSE 帧(spec §6.1,
        conversation_id 服务层补):"order_options" → 订单卡片帧,"ticket_preview" →
        工单预览帧;未知/缺失 type → WARN 不发帧。三种情况都标记 paused(线程确实挂起),
        其余节点增量不透传。

        partial_save_message 非 None(stream_reply)→ ch01 部分保存契约:仅流未正常
        走完且未暂停(挂起 ≠ 结束)才在 finally 落库;None(stream_resume)→ 异常
        直接上抛,零部分保存。
        """
        delta_parts: list[str] = []
        stream_completed = False
        paused = False
        try:
            async for mode, chunk in self.graph.astream(graph_input, config,
                                                        stream_mode=["custom", "updates"]):
                if mode == "custom":
                    event = chunk.get("data", chunk) if isinstance(chunk, dict) else chunk
                elif isinstance(chunk, dict) and "__interrupt__" in chunk:
                    (intr, *_rest) = chunk["__interrupt__"]
                    value = intr.value if isinstance(intr.value, dict) else {}
                    paused = True
                    event = self._interrupt_frame(value, conversation_id)
                    if event is None:
                        continue
                else:
                    continue    # 其余 updates(节点增量)不透传,事件面只有 custom + 卡片
                if (partial_save_message is not None and isinstance(event, dict)
                        and event.get("type") == "delta"):
                    delta_parts.append(event.get("content") or "")
                yield event
            stream_completed = True
        finally:
            if partial_save_message is not None and not stream_completed and not paused:
                # ch01 部分保存契约:仅异常/断连路径落库;正常走完 log_turn 已持久化
                # turn_messages(含 resolve_ctx 追加的本轮 HumanMessage),不得重复追加;
                # 暂停轮(paused)是挂起不是结束,同样不落(resume 完成后 log_turn 落整轮)
                turn: list = [HumanMessage(content=partial_save_message)]
                text = "".join(delta_parts)
                if text:
                    turn.append(AIMessage(content=text))
                await self.store.append(conversation_id, turn)
                if text:
                    # 终审修复(C1,D2 两侧锁步):部分保存把同一段 AI 文本同步进 checkpoint。
                    # 只补 AI——Human 早由 resolve_ctx 追加进 checkpoint,再补会重复;不同步则
                    # DB 比 checkpoint 多一条持久化种类,下轮 align 按下标配对整体错位(旧
                    # partial 会被当 DB 超前尾追加到本轮问题之后)。best-effort:checkpoint 写
                    # 失败不能把断连路径再炸一次,只 warn(下次部分保存仍会尝试对齐)。
                    try:
                        await self.graph.aupdate_state(
                            config, {"messages": [AIMessage(content=text)]})
                    except Exception as exc:  # noqa: BLE001 — best-effort,见上
                        logger.warning("[service] 部分保存 checkpoint 同步失败 thread=%s: %s",
                                       conversation_id, exc, exc_info=True)
