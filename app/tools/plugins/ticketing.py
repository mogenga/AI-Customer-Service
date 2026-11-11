# app/tools/plugins/ticketing.py
"""工单插件:登记 create_ticket,全目录唯一的写工具(kind="write")。

build 需要 DB 上下文才能生成可执行工具:工厂 `make_create_ticket` 在构造期就闭包绑定
session_factory 与 conversation_id,调用时直接建单并将会话置「已转人工」。启动快照阶段
没有会话上下文,此时返回空清单——create_ticket 在无 DB 形态下缺席,而不是让启动去连 DB
或报错;每轮覆盖构建时 ctx 补齐,再把字符串 conversation_id 归一成 int 绑定本轮会话。

build 只做纯构造:调工厂不会碰 DB,零外呼、零阻塞。
"""
from app.tools.catalog import PluginContext, ToolSpec
from app.tools.ticketing import make_create_ticket


def build(ctx: PluginContext) -> list[ToolSpec]:
    if ctx.session_factory is None or ctx.conversation_id is None:
        return []
    tool = make_create_ticket(ctx.session_factory, int(ctx.conversation_id))
    return [ToolSpec.make(tool, kind="write", source="builtin")]
