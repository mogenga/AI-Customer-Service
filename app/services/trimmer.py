"""token 预算裁剪:system 恒留不计数;非 system 从最新往回装,保底留最新 2 条,装不下的整条丢。

计数用 tiktoken cl100k_base 对所有上游做近似(±10% 级误差可接受,仅用于预算控制)。
"""
import functools
from collections.abc import Callable

from langchain_core.messages import BaseMessage, SystemMessage

FLOOR_KEEP = 2  # 保底保留的最新消息条数(不含 system)


@functools.lru_cache(maxsize=1)
def _default_counter() -> Callable[[str], int]:
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    return lambda s: len(enc.encode(s))


def trim_history(
    messages: list[BaseMessage],
    budget_tokens: int,
    counter: Callable[[str], int] | None = None,
) -> list[BaseMessage]:
    """裁剪历史 + 当前输入。budget 只约束非 system 消息;非 system 消息保持原顺序(system 归拢到输出开头);负预算时仍保底 2 条。"""
    count = counter if counter is not None else _default_counter()
    system = [m for m in messages if isinstance(m, SystemMessage)]
    rest = [m for m in messages if not isinstance(m, SystemMessage)]
    if not rest:
        return list(system)

    kept: list[BaseMessage] = []
    total = 0
    for i, msg in enumerate(reversed(rest)):
        cost = count(msg.text if isinstance(msg.text, str) else str(msg.text))
        if i >= FLOOR_KEEP and total + cost > budget_tokens:
            break
        kept.append(msg)
        total += cost
    kept.reverse()
    return system + kept
