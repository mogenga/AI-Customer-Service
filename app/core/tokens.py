# app/core/tokens.py
"""全章唯一的 token 估算口径:cl100k_base 近似计数,±10% 级误差可接受(仅用于预算控制)。

ch07 各处预算(入口超长拒绝 / 工具结果截断 / 分层裁剪 / 梗概投影 / agent 滑窗兜底与
model_ctx 留痕 / 启动自检)都从这里取数,不许再各写一套。编码器用 lru_cache 缓存:
加载一次,进程内口径恒定。ch02 裁剪模块的旧计数器已收敛到此,裁剪模块连同其预算字段
随 ch07 Task 10 退役——全仓只剩这一个 token 入口(D9)。
"""
import functools


@functools.lru_cache(maxsize=1)
def _encoder():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """估算一段文本的 token 数(cl100k_base,对所有上游模型做统一近似)。"""
    return len(_encoder().encode(text))
