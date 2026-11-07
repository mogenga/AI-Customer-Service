# app/services/summarizer.py
"""后台异步摘要器(spec D5/§5/D17):层 2 超预算时把批次压成一段梗概落表。

契约:
- 提示词(spec §5(评估校准版)逐字,评估集验证的对象):输入 = [System(SUMMARY_SYSTEM_PROMPT),
  Human(旧梗概背景段 + 批次渲染文本)];旧梗概只作背景(可空),输出只覆盖新批次,
  strip 后入表、不加任何前后缀。任务不接触 graph state,批次文本由 assemble_ctx 传参进来。
- 单飞守卫(实例内 set[str]):每会话至多一个在途任务,重复触发记 skip 并返回 False。
- 单次外呼 asyncio.wait_for(settings.summary_timeout_seconds);超时/异常一律记
  `summary fail: {err}` 并放行守卫——挂着不松会让层 2 永久超预算且每轮 skip。
- 自愈:完成才推进锚点(append_summary 单事务),失败/进程重启锚点未动,下次触发重来。
- 日志 D17 五态全走 logger "app.services.summarizer":
  trigger / start / done(第N段,耗时) / skip / fail。
"""
import asyncio
import logging
import time

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.config import Settings
from app.services.context_store import ContextStore

logger = logging.getLogger("app.services.summarizer")

SUMMARY_SYSTEM_PROMPT = """你是电商客服的对话摘要器。把【待压缩对话】压缩成一段梗概,供客服后续轮次了解早期对话。

规则:
1. 只提炼事实与诉求:问过哪款商品、报过的订单号/手机号等关键要素、明确诉求、还没解决的问题
2. 对话里没出现的内容一个字不许编;寒暄闲聊一概不留,不要对对话内容作评价或说明
3. 旧梗概只是背景,输出不得复述、合并或改写它们,只覆盖新批次
4. 长度几十到两百字,一段成文;整批没有可提炼的事实时只输出「无」"""


class Summarizer:
    """层 2 超预算触发的后台摘要任务体(触发判定在 assemble_ctx,本类只管压与落表)。

    实例内 `_inflight` 是单飞守卫,`_tasks` 持有在途任务引用防 GC;实例随闭包注入
    assemble_ctx 长活,进程内同会话天然共享一份守卫。
    """

    def __init__(self, llm: BaseChatModel, store: ContextStore, settings: Settings) -> None:
        self._llm = llm
        self._store = store
        self._settings = settings
        self._inflight: set[str] = set()
        self._tasks: set[asyncio.Task] = set()

    def kick_off(self, conversation_id: str, batch_text: str, from_msg_id: int, upto_msg_id: int,
                 old_summary: str, *, est_tokens: int, layer2_budget: int) -> bool:
        """层 2 超预算时调用;起后台任务立即返回 True,False = 单飞占用已 skip。"""
        if conversation_id in self._inflight:
            logger.warning("summary skip 会话已在摘要中")
            return False
        logger.info(f"summary trigger 层2 约 {est_tokens} token > 预算 {layer2_budget}")
        self._inflight.add(conversation_id)  # 守卫先占位再起任务,同步段内即生效
        try:
            task = asyncio.create_task(
                self._run(conversation_id, batch_text, from_msg_id, upto_msg_id, old_summary))
        except Exception as exc:  # noqa: BLE001 — 起任务失败不能拖累调用方本轮
            # 无运行中的事件循环才可能走到这里(assembler 在图内 async 上下文,理论不可达);
            # 守卫必须回滚:占着不放会让该会话层 2 永久超预算且每轮 skip(自愈前提是
            # 锚点未动 + 守卫空闲)。返回 False = 本轮没起任务,调用方照常走。
            self._inflight.discard(conversation_id)
            logger.warning(f"summary fail: 后台任务创建失败 {exc}")
            return False
        self._tasks.add(task)  # 持引用防 GC;结束由回调自动清位
        task.add_done_callback(self._tasks.discard)
        return True

    async def wait_done(self) -> None:
        """等待当前全部在途摘要任务结束(测试辅助;任务体自吞异常,不会 raise)。"""
        running = [t for t in self._tasks if not t.done()]
        if running:
            await asyncio.gather(*running)

    async def _run(self, conversation_id: str, batch_text: str, from_msg_id: int,
                   upto_msg_id: int, old_summary: str) -> None:
        """任务体:外呼(带超时)→ strip → append_summary(推进投影与锚点)→ done 留痕;
        任何异常记 fail 并释放守卫,守卫释放放 finally 必达。"""
        logger.info(f"summary start 覆盖({from_msg_id}..{upto_msg_id})")
        started = time.monotonic()
        try:
            background = ("【旧梗概(背景,勿复述)】\n" + old_summary + "\n\n" if old_summary else "")
            prompt = [
                SystemMessage(SUMMARY_SYSTEM_PROMPT),
                HumanMessage(background + "【待压缩对话】\n" + batch_text),
            ]
            resp = await asyncio.wait_for(
                self._llm.ainvoke(prompt), timeout=self._settings.summary_timeout_seconds)
            raw = getattr(resp, "content", resp)
            text = (raw if isinstance(raw, str) else str(raw)).strip()
            seq = await self._store.append_summary(conversation_id, from_msg_id, upto_msg_id, text)
            ms = int((time.monotonic() - started) * 1000)
            logger.info(f"summary done 第{seq}段 覆盖({from_msg_id}..{upto_msg_id}) 耗时{ms}ms")
        except Exception as exc:
            logger.warning(f"summary fail: {exc}", exc_info=True)
        finally:
            self._inflight.discard(conversation_id)
