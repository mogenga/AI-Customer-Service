# app/core/observability.py
"""ch09 观测装配:Langfuse 客户端/回调 handler 构造、意图标签、收尾关闭。

观测是旁路,不是依赖——三配置(langfuse_public_key / secret_key / base_url)不齐时:
不构造 client、不挂回调、**不 import langfuse**(SDK 只在函数内惰性导入),聊天/检索/
飞轮完全照常。配置经 pydantic Settings(.env),不依赖 SDK 读 os.environ,故构造
`Langfuse(...)` 时显式传三参。

两个实现要点(同仓库参考教程实现 `example/python/app/core/observability.py` 在自部署
Langfuse 上实测踩坑并跑通,本设计照搬结论,spec D4/D6):
1. `CallbackHandler` 必须子类化 `run_inline = True`。默认 False 时 LangChain 把回调丢进
   独立 executor task,OTel context 挂在别的 task 上;节点里 `propagate_attributes` 写
   不到当前 trace,标签静默丢失(看起来完全正确的代码)。
2. 意图标签用「新建一个零成本 event 观测」落地,而不是只 `with propagate_attributes(...):
   pass`——LangGraph 异步调度下当前 span 可能已 ended,OTel 对 ended span 的写入静默
   丢弃。event 观测必然存活,trace 级 metadata/tags 随它上提到整条 trace。

`tag_intent` 的签名被节点固定为 `(intent, confidence)`,拿不到 Settings,故启用状态
记在模块级开关 `_tagging_enabled`:`build_langfuse` 齐配置时置位、`shutdown_langfuse`
复位。单测无 key 时开关恒 False → 纯 no-op、零 import。
"""
import logging

from app.core.config import Settings

logger = logging.getLogger(__name__)

# 模块级启用开关:tag_intent 在节点内调用,拿不到 Settings(见模块 docstring)
_tagging_enabled = False


def langfuse_enabled(settings: Settings) -> bool:
    """三配置齐才启用;任缺(含 base_url 空串)都当未配置,观测整条链路 no-op。"""
    return bool(settings.langfuse_public_key and settings.langfuse_secret_key
                and settings.langfuse_base_url)


def build_langfuse(settings: Settings):
    """启用时构造 `(Langfuse client, run_inline handler)`;未配置返回 `(None, None)`。

    client 显式传三参构造(SDK 不读 .env);handler 经 `get_client()` 复用刚构造的
    单例(构造器把实例登记进 SDK 的资源表)。未配置时连 langfuse 都不 import。
    """
    global _tagging_enabled
    if not langfuse_enabled(settings):
        return None, None
    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

    client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
    )

    class _InlineCallbackHandler(CallbackHandler):
        """run_inline=True:回调在调用方协程内联执行(否则 OTel context 挂错 task,
        节点里的标签静默丢失,见模块 docstring)。"""

        run_inline = True

    _tagging_enabled = True
    return client, _InlineCallbackHandler()


def tag_intent(intent: str | None, confidence: float) -> None:
    """把本轮意图写进当前 trace 的 metadata + tag(Cost Control 按意图分堆的钩子)。

    未启用/意图为空 → no-op(不 import langfuse);任何异常只 WARN——观测失败不许
    影响业务流。标签用新建 event 观测落地,见模块 docstring 要点 2。
    """
    if not _tagging_enabled or not intent:
        return
    try:
        from langfuse import get_client, propagate_attributes

        with propagate_attributes(
                metadata={"intent": intent, "intent_confidence": f"{confidence:.2f}"},
                tags=[f"intent:{intent}"]):
            get_client().create_event(name="intent-tagged")
    except Exception:  # noqa: BLE001 —— 观测是旁路,失败只留痕
        logger.warning("[observability] tag_intent 失败(已忽略)", exc_info=True)


def shutdown_langfuse(client) -> None:
    """lifespan 收尾:flush + shutdown;异常只 WARN(可观测不能拦住关停)。"""
    global _tagging_enabled
    _tagging_enabled = False
    if client is None:
        return
    try:
        client.flush()
        client.shutdown()
    except Exception:  # noqa: BLE001 —— 关停路径同理,只留痕
        logger.warning("[observability] langfuse shutdown 失败(已忽略)", exc_info=True)
