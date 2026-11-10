# app/tools/plugins/__init__.py
"""内置工具插件目录:模块暴露 `build(ctx: PluginContext) -> list[ToolSpec]` 即被
`app.tools.catalog.discover_plugins` 收录(启动快照 + 每轮覆盖两段构建,见 Task 6 runtime)。

build 必须纯构造、零外呼、零阻塞:禁止在 build 里连 DB / HTTP。需要会话或工厂的插件
从 ctx 取(settings / session_factory / conversation_id),上下文暂缺时返回空清单。
"""
