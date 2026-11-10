# app/tools/plugins/echo_demo.py
"""演示插件:登记一个只读回显工具(验收 1)。新增本文件即被 discover_plugins 收录。"""
from langchain_core.tools import tool

from app.tools.catalog import PluginContext, ToolSpec


@tool
async def echo(text: str) -> str:
    """回显文本(演示用)。
    Args:
      text: 要回显的文本
    """
    return text


def build(ctx: PluginContext) -> list[ToolSpec]:
    return [ToolSpec.make(echo)]
