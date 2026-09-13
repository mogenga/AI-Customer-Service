"""token 预算裁剪:system 恒留不计数;非 system 从最新往回按「单元」装,保底留最新 2 条消息(按组扩展),装不下的整单元丢。

单元 = 单条消息,或 assistant(tool_calls) 与其后全部紧邻 ToolMessage 成组;组不可拆,防裁出孤儿 ToolMessage。
计数用 tiktoken cl100k_base 对所有上游做近似(±10% 级误差可接受,仅用于预算控制)。
"""
import functools
from collections.abc import Callable

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage

FLOOR_KEEP = 2  # 保底保留的最新「消息」条数(按组扩展,见 _group_units)


@functools.lru_cache(maxsize=1)
def _default_counter() -> Callable[[str], int]:
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    return lambda s: len(enc.encode(s))


def _group_units(messages: list[BaseMessage]) -> list[list[BaseMessage]]:
    """assistant(tool_calls) 与其后紧邻的 ToolMessage 成一个不可拆单元,防裁出孤儿 ToolMessage。"""
    units: list[list[BaseMessage]] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if isinstance(m, AIMessage) and m.tool_calls:
            group = [m]
            i += 1
            while i < len(messages) and isinstance(messages[i], ToolMessage):
                group.append(messages[i])
                i += 1
            units.append(group)
        else:
            units.append([m])
            i += 1
    return units


def trim_history(
    messages: list[BaseMessage],
    budget_tokens: int,
    counter: Callable[[str], int] | None = None,
) -> list[BaseMessage]:
    """裁剪历史 + 当前输入。budget 只约束非 system 消息;非 system 消息按单元保持原顺序(system 归拢到输出开头);负预算时仍保底最新 2 条消息(按组扩展)。"""
    count = counter if counter is not None else _default_counter()
    system = [m for m in messages if isinstance(m, SystemMessage)]
    rest = [m for m in messages if not isinstance(m, SystemMessage)]
    if not rest:
        return list(system)

    kept_units: list[list[BaseMessage]] = []
    total = 0
    floor_msgs = 0          # 已保底的消息条数(整组一起计)
    for unit in reversed(_group_units(rest)):
        cost = sum(count(m.text if isinstance(m.text, str) else str(m.text)) for m in unit)
        if floor_msgs >= FLOOR_KEEP and total + cost > budget_tokens:
            break
        kept_units.append(unit)
        total += cost
        floor_msgs += len(unit)
    kept_units.reverse()    # 只反单元序,不反组内顺序
    return system + [m for unit in kept_units for m in unit]
