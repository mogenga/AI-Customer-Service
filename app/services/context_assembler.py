# app/services/context_assembler.py
"""组装器·对齐与切层(spec D2/D4/D6):checkpoint↔DB 顺序对齐 + 锚点切层,纯函数无 I/O 无 LLM。

D2 三段对齐契约(一次遍历,单一游标扫 rows,绝不比对文本内容——部分保存/崩溃场景文本会漂移):
- 匹配前缀:持久化种类(HumanMessage / 无 tool_calls 且正文非空的 AIMessage)在 checkpoint
  序列与 DB 行序列里各自严格递增,按下标一一配对——内容取 checkpoint,id 取对应 DB 行;
- DB 超前尾(checkpoint 先耗尽、rows 有剩——崩溃部分保存多出的整轮):剩余行按 role 转
  Human/AI 文本消息入带(id 随行),checkpoint 已无内容可配;
- checkpoint 超前尾(rows 先耗尽——本轮在途):从第一个无行可配的消息起,连同其后所有消息
  原样作为 in-flight 返回,不参与分层。
带内非持久化消息(ToolMessage / 空 AI 申请)继承其后继持久化消息的行 id:锚点按整轮粒度
切层,工具组必须与同一轮的持久化消息同层,否则整轮切割会拆出孤儿工具(整轮切割不拆工具组)。

层语义(D4/D6):层 2 = (summary_upto, layer1_from] 左开右闭,层 1 = id > layer1_from;
任一锚点为 None(新会话 / InMemory 退化)→ 层 2 空、全量层 1 原文。token 口径全链路唯一
(D9):count 参数注入,默认 app.core.tokens.count_tokens(cl100k);层 1 tokens 含带内
工具消息全文(层 1 是原文,工具往返计账)。

assemble 本任务形态(Task 6 才接渲染/降级/触发):align → slice → model_history =
层 2 原文占位 + 层 1 原文 + in-flight 原样收尾——in-flight 计入 model_history 使无锚点
退化形态直通全量 history(D3「无锚点 = 全量层 1,行为退化但正确」),Task 6 装配最终
prompt 时再按 D6 重排;layer1_from_new / batch_* 恒空(Task 6 填)。
"""
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.core.tokens import count_tokens
from app.services.context_budget import HistoryBudget
from app.services.context_store import ContextRow, ContextSnapshot

# Task 6 层 2 渲染阈值(D6):assistant 终稿保留前 KEEP_CHARS 字;工具结果 ≤
# TOOL_KEEP_TOKENS 保留原文,超出渲染省略行。本任务只定义,渲染逻辑归 Task 6。
KEEP_CHARS = 60
TOOL_KEEP_TOKENS = 100


@dataclass
class BandItem:
    """带内一项:checkpoint 消息(或 DB 超前尾转出的文本消息)+ 其归属行 id。"""

    msg: BaseMessage
    msg_id: int


@dataclass
class AssembleResult:
    """assemble_ctx 节点三整键 + Task 6 回填位(D3):meta 供观测,layer1_from_new /
    batch_* 本任务恒空。"""

    ctx_summary: str
    model_history: list[BaseMessage]
    ctx_meta: dict  # summary_upto/layer1_from/layer1_tokens/layer2_tokens/demoted/summary_fired
    layer1_from_new: int | None
    batch_text: str | None
    batch_from: int
    batch_upto: int


def _is_persisted(msg: BaseMessage) -> bool:
    """持久化种类判定(D2):HumanMessage,或无 tool_calls 且正文(去空白)非空的 AIMessage。"""
    if isinstance(msg, HumanMessage):
        return True
    return isinstance(msg, AIMessage) and not msg.tool_calls and bool(msg.text.strip())


def _msg_text(msg: BaseMessage) -> str:
    """token 估算输入:BaseMessage.text;非 str 兜底 str()(纯文本口径)。"""
    text = msg.text
    return text if isinstance(text, str) else str(text)


def _row_message(row: ContextRow) -> BaseMessage:
    """DB 超前尾:行按 role 转文本消息(user→Human,其余→AI),id 随行。"""
    if row.role == "user":
        return HumanMessage(content=row.content)
    return AIMessage(content=row.content)


def align(history: list[BaseMessage], rows: list[ContextRow]) -> tuple[list[BandItem], list[BaseMessage]]:
    """顺序对齐(D2):持久化种类按下标一一配对,不比对文本内容。

    带内非持久化消息继承其后继持久化消息的行 id(整轮切割不拆工具组);rows 有剩按 role
    转文本消息入带(DB 超前尾);history 从第一个无行可配的消息起全部原样进 in-flight
    (checkpoint 超前尾,含尾部无后继的工具组——工具不落库,永远配不上行)。
    """
    band: list[BandItem] = []
    in_flight: list[BaseMessage] = []
    pending: list[BaseMessage] = []  # 已入带资格、等后继持久化消息定 id 的非持久化消息
    ri = 0
    for msg in history:
        if ri >= len(rows):  # rows 先耗尽:从这里起(含挂起的工具组)全是本轮在途
            in_flight.extend(pending)
            pending.clear()
            in_flight.append(msg)
        elif _is_persisted(msg):
            msg_id = rows[ri].msg_id
            band.extend(BandItem(p, msg_id) for p in pending)  # 工具组随后继消息同 id
            pending.clear()
            band.append(BandItem(msg, msg_id))
            ri += 1
        else:
            pending.append(msg)
    in_flight.extend(pending)  # 尾部工具组无后继可继承 → 本轮在途 ReAct
    for row in rows[ri:]:      # DB 超前尾:剩余行转文本消息入带
        band.append(BandItem(_row_message(row), row.msg_id))
    return band, in_flight


def slice_layers(
    band: list[BandItem],
    summary_upto: int | None,
    layer1_from: int | None,
    count=count_tokens,
) -> tuple[list[BandItem], list[BandItem], int, int]:
    """锚点切层(D4/D6):层 2 = (summary_upto, layer1_from],层 1 = id > layer1_from。

    任一锚点为 None → 层 2 空、全量层 1。返回 (层 2, 层 1, 层 2 tokens, 层 1 tokens),
    tokens = count(消息文本) 之和,层 1 含带内工具消息全文。
    """
    if summary_upto is None or layer1_from is None:
        layer2: list[BandItem] = []
        layer1: list[BandItem] = list(band)
    else:
        layer2 = [it for it in band if summary_upto < it.msg_id <= layer1_from]
        layer1 = [it for it in band if it.msg_id > layer1_from]

    def _tokens(items: list[BandItem]) -> int:
        return sum(count(_msg_text(it.msg)) for it in items)

    return layer2, layer1, _tokens(layer2), _tokens(layer1)


def assemble(
    history: list[BaseMessage],
    snapshot: ContextSnapshot,
    budget: HistoryBudget,  # noqa: ARG001  本任务不消费,Task 6 降级/触发判定用(签名逐字固定)
    count=count_tokens,
) -> AssembleResult:
    """align → slice → 组装(D3 三整键的本任务形态):层 2 原文占位 + 层 1 原文 +
    in-flight 原样收尾;ctx_meta 带锚点与两层 tokens;降级/批量退火字段恒空(Task 6 填)。"""
    band, in_flight = align(history, snapshot.rows)
    layer2, layer1, layer2_tokens, layer1_tokens = slice_layers(
        band, snapshot.summary_upto, snapshot.layer1_from, count)
    model_history = [it.msg for it in layer2] + [it.msg for it in layer1] + list(in_flight)
    return AssembleResult(
        ctx_summary=snapshot.summary,
        model_history=model_history,
        ctx_meta={
            "summary_upto": snapshot.summary_upto,
            "layer1_from": snapshot.layer1_from,
            "layer1_tokens": layer1_tokens,
            "layer2_tokens": layer2_tokens,
            "demoted": False,
            "summary_fired": False,
        },
        layer1_from_new=None,
        batch_text=None,
        batch_from=0,
        batch_upto=0,
    )
