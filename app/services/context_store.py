# app/services/context_store.py
"""上下文仓储协议 + 快照数据类 + 内存假;MySQL 实现在 context_store_mysql.py。

契约(spec D2/D4/D5,两实现逐条对齐):
- 锚点只表达边界不搬数据:id ≤ summary_upto 已进梗概(层 3),summary_upto 之后到
  layer1_from 为层 2(半压渲染),layer1_from 之后为层 1(原文);降级只挪 id。
- 摘要一段一行只追加(append_summary 只 INSERT 新段,压完的段落绝不回炉重压);
  conversations.summary 是「全部段落按 seq 拼 \\n\\n」的投影缓存,读时直接当全文用,
  每次追加段落时在事务里重建。
- load_context 行过滤(spec D2 老会话脏数据):role=='user' 或 (role=='assistant' 且
  正文非空且不带 tool_calls)才保留——ch02–06 落过库的 tool 行、空正文 assistant 行
  与「tool_calls + 正文」assistant 行在读取侧剔除,不参与对齐与分层;结果按消息 id
  升序。最后一项(终审 I1 修复)是持久化谓词的反面镜像:_is_persisted/_persistable
  不认带 tool_calls 的 AI,读取侧若还留着它,重灌历史会把该行重建为 AI(tool_calls,
  正文)进 checkpoint,两侧持久化条数错位、后续行整体串位。
- 不存在的会话:load_context 返回全空 snapshot(锚点 None、summary ""、rows 空),
  save_layer1_from / append_summary 抛 ValueError。
"""
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ContextRow:
    """messages 表一行经读取侧过滤后的形态(不含 tool 行、空正文 assistant 行与
    「tool_calls + 正文」assistant 行)。

    tool_calls 只作过滤输入:播种内存假件的老数据形态时用(真库 MySQL 端在 SQL 里
    过滤,读取产物恒为 None);行进了 snapshot 就已是纯文本消息,对齐/分层不再看它。
    """

    msg_id: int
    role: str  # ∈ {"user", "assistant"}
    content: str
    tool_calls: list | None = None


@dataclass(frozen=True)
class ContextSnapshot:
    """一次 load_context 的产物:两个锚点 + 投影全文 + 过滤后的消息行。"""

    summary_upto: int | None
    layer1_from: int | None
    summary: str  # 投影全文,无 = ""
    rows: list[ContextRow]


class ContextStore(Protocol):
    """assemble_ctx / 后台摘要经此读写锚点、投影与段落;签名被后续任务逐字消费。"""

    async def load_context(self, conversation_id: str) -> ContextSnapshot: ...

    async def save_layer1_from(self, conversation_id: str, msg_id: int) -> None: ...

    async def append_summary(self, conversation_id: str, from_msg_id: int, upto_msg_id: int, content: str) -> int:
        """追加一段摘要(闭区间 [from_msg_id, upto_msg_id]),单事务内重建投影并推进
        summary_upto,返回本段 seq(同会话内 COALESCE(MAX(seq),0)+1,从 1 开始)。"""
        ...


def _keep_row(role: str, content: str, tool_calls: object = None) -> bool:
    """读取侧行过滤:只留 user 原话与「正文非空且无 tool_calls」的 assistant 终稿
    (两实现同一条规则,与 context_assembler._is_persisted 互为镜像)。"""
    if role == "user":
        return True
    return role == "assistant" and content != "" and not tool_calls


class InMemoryContextStore:
    """同协议内存假:dict 存储,无 DB 也能跑,供 assembler / summarizer 单测用。

    语义逐条对齐 MySQL 实现:同款行过滤、同款 ValueError、同款 seq/投影推导。
    内部行允许播种脏行(role='tool' / 空正文),load 时照 MySQL 同款规则滤掉,
    这样单测看到的 snapshot 与真库形态一致。
    """

    def __init__(self) -> None:
        # 会话 → 消息行(原样收,含脏行,读取侧过滤);会话 → 层 1 锚点;
        # 会话 → 段落 [(from_msg_id, upto_msg_id, content)],下标即 seq-1(只追加)
        self._rows: dict[str, list[ContextRow]] = {}
        self._layer1_from: dict[str, int | None] = {}
        self._segments: dict[str, list[tuple[int, int, str]]] = {}

    def seed(self, conversation_id: str, rows: list[ContextRow]) -> None:
        """播种一个会话(单测建数据用,非协议方法);rows 可含脏行,load 时过滤。"""
        self._rows[conversation_id] = list(rows)
        self._layer1_from.setdefault(conversation_id, None)
        self._segments.setdefault(conversation_id, [])

    async def load_context(self, conversation_id: str) -> ContextSnapshot:
        rows = sorted(
            (r for r in self._rows.get(conversation_id, [])
             if _keep_row(r.role, r.content, r.tool_calls)),
            key=lambda r: r.msg_id,
        )
        segments = self._segments.get(conversation_id, [])
        return ContextSnapshot(
            summary_upto=segments[-1][1] if segments else None,
            layer1_from=self._layer1_from.get(conversation_id),
            summary="\n\n".join(seg[2] for seg in segments),
            rows=rows,
        )

    async def save_layer1_from(self, conversation_id: str, msg_id: int) -> None:
        if conversation_id not in self._rows:
            raise ValueError(f"会话不存在: {conversation_id}")
        self._layer1_from[conversation_id] = msg_id

    async def append_summary(self, conversation_id: str, from_msg_id: int, upto_msg_id: int, content: str) -> int:
        if conversation_id not in self._rows:
            raise ValueError(f"会话不存在: {conversation_id}")
        segments = self._segments[conversation_id]
        segments.append((from_msg_id, upto_msg_id, content))
        return len(segments)
