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

assemble 最终形态(Task 6 收口):align → slice → 降级(D4)→ 触发判定(D5)→ 拼装。
降级只挪锚点不搬数据:层 1 tokens 超预算按整轮(Human 起界)把最老轮批退进层 2,
新锚点 = 该轮最后一条 msg_id,至装下或只剩一轮止(单轮自身超预算不硬退);in-flight
不在层 1 带里,永不退入。层 2 进 prompt 前按 D6 半压渲染,产物类型纯度:只含文本形态
Human/AI,tool_calls 与工具结果一律折成 assistant 侧文本行。触发判定在降级后按渲染
产物计层 2 tokens,超预算只置 summary_fired 判定位,起后台摘要任务归 Task 8 节点;
batch_from/batch_upto 仅在 batch_text 非 None 时有意义。
"""
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from app.core.tokens import count_tokens
from app.services.context_budget import HistoryBudget
from app.services.context_store import ContextRow, ContextSnapshot

# 层 2 半压渲染阈值(D6):assistant 终稿保留前 KEEP_CHARS 字(超出截断 +「……」);
# 工具结果 ≤ TOOL_KEEP_TOKENS 保留原文,超出渲染省略行(n = 原文 token 估算)。
KEEP_CHARS = 60
TOOL_KEEP_TOKENS = 100


@dataclass
class BandItem:
    """带内一项:checkpoint 消息(或 DB 超前尾转出的文本消息)+ 其归属行 id。"""

    msg: BaseMessage
    msg_id: int


@dataclass
class AssembleResult:
    """assemble_ctx 节点三整键(D3):meta 供观测(layer1_from 为降级后现行锚点,
    layer2_tokens 按渲染产物计);layer1_from_new 仅降级时非 None,交调用方持久化;
    batch_text 仅摘要触发时非 None,batch_from/batch_upto 届时为层 2 批次边界。"""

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


# ── 层 2 半压渲染(D6)────────────────────────────────────────────────

def _tool_result_line(text: str, count=count_tokens) -> str:
    """工具结果行(D6):≤ TOOL_KEEP_TOKENS 保留原文,超出渲染省略行(n=原文估算)。"""
    n = count(text)
    if n <= TOOL_KEEP_TOKENS:
        return f"[工具结果] {text}"
    return f"[工具结果约 {n} token 已省略]"


def render_layer2(items: list[BandItem], count=count_tokens) -> list[BaseMessage]:
    """层 2 半压渲染(spec D6,类型纯度):产物只含文本形态 Human/AI 消息——
    不出现 ToolMessage 对象,任何 AI 不带 tool_calls,工具往返整体折成 assistant 侧文本。

    - HumanMessage 一字不动;
    - AI 文本 ≤ KEEP_CHARS 字原样,超出截前 60 字 +「……」;
    - AI(tool_calls) 组 = 该 AI 与其后紧邻的 ToolMessage 项折成一条 AI 文本:首行
      「[客服调用工具 <name1、name2>]」(名字取 tool_calls,、-join),其后每条工具
      结果一行(按 _tool_result_line 规则);
    - 孤儿 ToolMessage(带内无前导 AI(tool_calls))按工具结果规则自成一条 AI 行。
    """
    out: list[BaseMessage] = []
    i = 0
    while i < len(items):
        msg = items[i].msg
        if isinstance(msg, HumanMessage):
            out.append(HumanMessage(content=_msg_text(msg)))
            i += 1
        elif isinstance(msg, AIMessage) and msg.tool_calls:
            names = "、".join(str(tc["name"]) for tc in msg.tool_calls)
            lines = [f"[客服调用工具 {names}]"]
            i += 1
            while i < len(items) and isinstance(items[i].msg, ToolMessage):
                lines.append(_tool_result_line(_msg_text(items[i].msg), count))
                i += 1
            out.append(AIMessage(content="\n".join(lines)))
        elif isinstance(msg, ToolMessage):  # 孤儿工具:组外无前导 AI(tool_calls)
            out.append(AIMessage(content=_tool_result_line(_msg_text(msg), count)))
            i += 1
        else:  # AI 文本:半压唯一允许的正文损耗点
            text = _msg_text(msg)
            out.append(AIMessage(
                content=text if len(text) <= KEEP_CHARS else text[:KEEP_CHARS] + "……"))
            i += 1
    return out


# ── 降级(D4)与触发判定(D5)───────────────────────────────────────

def _turn_spans(items: list[BandItem]) -> list[tuple[int, int]]:
    """层 1 带的整轮边界(D4 降级粒度=整轮):每轮以 HumanMessage 起界,轮内非持久化
    消息(AI 申请/工具结果)随其前 Human 同轮。返回 [(start, end)] 左闭右开下标,
    最老在前;首个 Human 之前的散件不属于任何轮(锚点前移时随新锚点自然扫入层 2)。"""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for i, it in enumerate(items):
        if isinstance(it.msg, HumanMessage):
            if start is not None:
                spans.append((start, i))
            start = i
    if start is not None:
        spans.append((start, len(items)))
    return spans


def _demote_turns(
    band: list[BandItem],
    summary_upto: int | None,
    layer1_from: int | None,
    budget: HistoryBudget,
    count=count_tokens,
) -> tuple[int | None, list[BandItem], list[BandItem], int]:
    """D4 降级循环(降级只挪锚点不搬数据):层 1 tokens 超预算时按整轮把最老轮批退进
    层 2——新锚点 = 该轮最后一条 msg_id(锚点只前移,绝不回移),至装下或只剩一轮止;
    单轮自身超预算不硬退(预留兜着,不崩)。in-flight 不在层 1 带里,永不退入。
    返回 (layer1_from_new(未降级为 None), 层 2 带, 层 1 带, 层 1 tokens)。"""
    if summary_upto is None:
        # 无摘要锚点(新会话/InMemory 退化/legacy 双 NULL)→ 无层 2 可退入,降级整体跳过
        # (spec §4 退化形态:无层 2 → 不降级;锚点成对写,summary_upto=None ⇒ 没压过摘要)。
        # 不加此守卫则 slice_layers 对 None 锚点短路返回全量层 1,锚点前移被无视,
        # 层 1 超预算时循环不终止(评审 Critical 回归:test_demote_skipped_without_summary_anchor)。
        layer2, layer1, _, layer1_tokens = slice_layers(band, summary_upto, layer1_from, count)
        return None, layer2, layer1, layer1_tokens
    layer1_from_new: int | None = None
    _, layer1, _, layer1_tokens = slice_layers(band, summary_upto, layer1_from, count)
    while layer1_tokens > budget.layer1:
        spans = _turn_spans(layer1)
        if len(spans) < 2:  # 只剩一轮(或无整轮):不硬退
            break
        layer1_from = layer1[spans[0][1] - 1].msg_id  # 最老轮最后一条 msg_id = 新锚点
        layer1_from_new = layer1_from
        _, layer1, _, layer1_tokens = slice_layers(band, summary_upto, layer1_from, count)
    layer2, layer1, _, layer1_tokens = slice_layers(band, summary_upto, layer1_from, count)
    return layer1_from_new, layer2, layer1, layer1_tokens


def _summary_trigger(
    rendered: list[BaseMessage],
    layer2: list[BandItem],
    layer1_from: int | None,  # 层 2 带非空时必为 int(两锚点齐才会切出层 2)
    budget: HistoryBudget,
    count=count_tokens,
) -> tuple[str | None, int, int, bool, int]:
    """D5 触发判定(只判定不起任务):按渲染产物计层 2 tokens,> budget.layer2 且
    层 2 带非空才触发——summary_fired 只表判定,起后台摘要任务归 Task 8 节点。
    返回 (batch_text, batch_from, batch_upto, fired, 层 2 渲染 tokens);batch_from =
    层 2 最小 msg_id,batch_upto = 现行 layer1_from(降级后),batch_text = 渲染产物
    逐条的「用户:/客服: 」行;未触发恒 (None, 0, 0, False, tokens)。"""
    tokens = sum(count(_msg_text(m)) for m in rendered)
    if not layer2 or tokens <= budget.layer2:
        return None, 0, 0, False, tokens
    lines = [
        f"用户: {_msg_text(m)}" if isinstance(m, HumanMessage) else f"客服: {_msg_text(m)}"
        for m in rendered
    ]
    return "\n".join(lines), min(it.msg_id for it in layer2), layer1_from, True, tokens


def assemble(
    history: list[BaseMessage],
    snapshot: ContextSnapshot,
    budget: HistoryBudget,
    count=count_tokens,
) -> AssembleResult:
    """align → slice → 降级(D4)→ 触发判定(D5)→ 拼装(D3 三整键最终形态):
    model_history = 层 2 半压渲染 + 层 1 原文 + in-flight 原样收尾。降级只挪锚点
    (layer1_from_new 交调用方持久化,本函数纯函数不落库);触发只置判定位
    (summary_fired,起任务归 Task 8 节点);ctx_meta.layer1_from 为降级后现行锚点,
    layer2_tokens 按渲染产物计(D5 触发口径,层 2 实际发给模型的形态)。"""
    band, in_flight = align(history, snapshot.rows)
    layer1_from_new, layer2, layer1, layer1_tokens = _demote_turns(
        band, snapshot.summary_upto, snapshot.layer1_from, budget, count)
    current_from = layer1_from_new if layer1_from_new is not None else snapshot.layer1_from
    rendered = render_layer2(layer2, count)
    batch_text, batch_from, batch_upto, fired, layer2_tokens = _summary_trigger(
        rendered, layer2, current_from, budget, count)
    return AssembleResult(
        ctx_summary=snapshot.summary,
        model_history=rendered + [it.msg for it in layer1] + list(in_flight),
        ctx_meta={
            "summary_upto": snapshot.summary_upto,
            "layer1_from": current_from,
            "layer1_tokens": layer1_tokens,
            "layer2_tokens": layer2_tokens,
            "demoted": layer1_from_new is not None,
            "summary_fired": fired,
        },
        layer1_from_new=layer1_from_new,
        batch_text=batch_text,
        batch_from=batch_from,
        batch_upto=batch_upto,
    )
