# app/tools/runtime.py
"""内置插件两段运行时(D15):启动快照 + 每轮覆盖。

启动快照:`startup_catalog()` 用 `PluginContext(settings)` 全量 build 一次,结果进程内
缓存,幂等(第二次调用返回同一目录)——启动阶段没有会话上下文,需要 DB 的插件(建单)
此时自然缺席,而不是让启动去连 DB。每轮覆盖:`round_catalog(conversation_id)` 以
`PluginContext(settings, session_factory, conversation_id)` 逐插件重 build,结果覆盖
启动快照的同名项(登记序不变);纯静态工具每轮重建等价项,覆盖无感知。

不清表两条(ruling):插件本轮返回空清单(上下文暂缺,如无 DB 形态)→ 启动快照项原样
保留;插件本轮 build 抛错(如 conversation_id 非数字)→ 只 WARN 并保留启动快照项,
绝不让一个插件把整轮清单打空、更不上抛到对话链路。

conversation_id 原样透传:生产形态的 thread_id 是 DB 数字 id 的字符串形,归一/绑定
由插件自己决定(ticketing 里 int(cid)),本模块不做防御性转换。
"""
import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.tools.catalog import PluginContext, ToolCatalog, ToolSpec, discover_plugins

logger = logging.getLogger(__name__)


class AppPluginRuntime:
    """内置插件的两段构建器:启动快照缓存 + 每轮带会话上下文的覆盖构建。"""

    def __init__(self, settings: Settings,
                 session_factory: async_sessionmaker[AsyncSession] | None = None) -> None:
        self.settings = settings
        self.session_factory = session_factory
        self._builds = discover_plugins()
        self._startup: ToolCatalog | None = None

    def startup_catalog(self) -> ToolCatalog:
        """启动快照:全插件 build(PluginContext(settings)),幂等缓存。"""
        if self._startup is None:
            specs = []
            for build in self._builds:
                specs.extend(build(PluginContext(self.settings)))
            self._startup = ToolCatalog(specs)
        return self._startup

    def round_catalog(self, conversation_id: str | None) -> ToolCatalog:
        """本轮目录:复制启动快照 + 逐插件重 build 覆盖同名项;空结果/异常都不清表。"""
        merged: dict[str, ToolSpec] = {spec.name: spec for spec in self.startup_catalog().list()}
        ctx = PluginContext(self.settings, self.session_factory, conversation_id)
        for build in self._builds:
            try:
                specs = build(ctx)
            except Exception as exc:      # 插件坏一轮不清表,更不拦这一轮对话
                logger.warning("插件本轮 build 失败,沿用启动快照项: %s: %s",
                               type(exc).__name__, exc)
                continue
            for spec in specs:
                merged[spec.name] = spec   # 覆盖同名项;空清单自然不动快照
        return ToolCatalog(merged.values())
