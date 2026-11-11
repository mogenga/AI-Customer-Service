# app/tools/catalog.py
"""工具登记面:ToolSpec / ToolCatalog / PluginContext / 插件发现。

ch08 把「有哪些工具可给模型用」从各调用点收口成一份进程内登记表:每条是 ToolSpec
(name / description / parameters / kind / source / mcp_server / tool 七字段),
LangChain `BaseTool` 仍是真正的可调用体,spec 只是元数据外壳——执行引擎判读写与审计
靠它,不另做适配层。「名 / 描述 / JSON Schema 三样缺一即报错」是**构造期**不变式而非
文档约定:参数与描述直接喂给模型,缺件就该在登记那一刻拒绝,而不是等模型调用时才炸。

合并规则:MCP 与内置重名时 MCP 覆盖内置并 WARN(物流接管的机制保障);同源重名同样
WARN、后者覆盖前者——清单任何时刻同名项只有一个。内置插件在 `app/tools/plugins/` 下,
模块暴露 `build(ctx) -> list[ToolSpec]` 即被 discover_plugins 收录;build 必须纯构造、
零外呼、零阻塞。单模块导入失败只 ERROR 日志并跳过,绝不拦启动:一个写坏的插件不该让
客服服务起不来(启动快照与每轮覆盖两段构建见 Task 6 的 runtime)。
"""
import importlib
import logging
import pkgutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

from langchain_core.tools import BaseTool

from app.core.config import Settings
from app.tools import plugins as _plugins_pkg

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PluginContext:
    """插件 build 的入参:启动快照时只有 settings,每轮覆盖时补齐会话上下文。"""
    settings: Settings
    session_factory: object | None = None
    conversation_id: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    """一条工具登记项:元数据(spec)+ 可调用体(tool)。"""
    name: str
    description: str
    parameters: dict          # JSON Schema
    kind: Literal["read", "write"]
    source: Literal["builtin", "mcp"]
    mcp_server: str | None
    tool: BaseTool

    def __post_init__(self) -> None:
        # 三样缺一即报错:构造期不变式,不留给执行期
        if not (self.name and self.description
                and isinstance(self.parameters, dict) and self.parameters):
            raise ValueError(
                f"ToolSpec 不合法({self.name or '<无名>'}):name/description/parameters "
                "三样必须齐备且非空(parameters 为 JSON Schema 字典)")

    @classmethod
    def make(cls, tool: BaseTool, *, kind: Literal["read", "write"] = "read",
             source: Literal["builtin", "mcp"] = "builtin",
             mcp_server: str | None = None) -> "ToolSpec":
        """从 BaseTool 取元数据拼 spec:description 用 tool.description,
        parameters 用 tool.args_schema.model_json_schema();无 args_schema / 非 pydantic → ValueError。
        MCP adapter 转出的工具 args_schema 直接就是 JSON Schema 字典,原样采用。"""
        args_schema = getattr(tool, "args_schema", None)
        if args_schema is None:
            raise ValueError(f"工具 {getattr(tool, 'name', '<无名>')} 缺 args_schema,无法生成参数 Schema")
        if isinstance(args_schema, dict):     # MCP 工具:adapters 已给 JSON Schema 字典
            parameters = args_schema
        else:
            try:
                parameters = args_schema.model_json_schema()
            except Exception as exc:      # 非 pydantic 的 args_schema(如裸类)落这
                raise ValueError(f"工具 {getattr(tool, 'name', '<无名>')} 的 args_schema 无法生成 JSON Schema: "
                                 f"{type(exc).__name__}: {exc}") from exc
        return cls(
            name=getattr(tool, "name", ""),
            description=getattr(tool, "description", "") or "",
            parameters=parameters,
            kind=kind,
            source=source,
            mcp_server=mcp_server,
            tool=tool,
        )


class ToolCatalog:
    """进程内工具登记表:登记序稳定(dict 插入序),同名覆盖。"""

    def __init__(self, specs: Iterable[ToolSpec]) -> None:
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: ToolSpec) -> None:
        existing = self._specs.get(spec.name)
        if existing is not None:
            if existing.source == "mcp" and spec.source == "builtin":
                # 「MCP 覆盖内置」不分登记先后:内置不得顶掉同名 MCP
                logger.warning("内置工具 %s 与同名 MCP 工具重复登记,保留 MCP 工具", spec.name)
                return
            if existing.source == spec.source:
                logger.warning("同名工具重复登记: %s(source=%s),后者覆盖前者",
                               spec.name, spec.source)
            else:
                logger.warning("MCP 工具 %s 覆盖内置同名工具(server=%s)",
                               spec.name, spec.mcp_server)
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def names(self) -> list[str]:
        return list(self._specs)

    def list(self) -> list[ToolSpec]:
        return list(self._specs.values())


def discover_plugins() -> list[Callable[[PluginContext], list[ToolSpec]]]:
    """扫 `app/tools/plugins/`:模块有 build 才收;单模块导入异常 ERROR 跳过。"""
    builds: list[Callable[[PluginContext], list[ToolSpec]]] = []
    for info in pkgutil.iter_modules(_plugins_pkg.__path__):
        module_name = f"{_plugins_pkg.__name__}.{info.name}"
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:      # 一个坏插件不拦启动
            logger.error("插件 %s 导入失败,已跳过: %s: %s",
                         module_name, type(exc).__name__, exc)
            continue
        build = getattr(module, "build", None)
        if callable(build):
            builds.append(build)
    return builds
