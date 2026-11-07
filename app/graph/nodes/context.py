# app/graph/nodes/context.py
"""assemble_ctx 节点(ch07 图拓扑首站,spec §3/§4):START 后第一站,读锚点/投影/摘要表,
对齐·分层·降级·触发后台摘要,产出 ctx_* 三整键(ctx_summary/model_history/ctx_meta)。

每轮执行序(spec §4):
  1. 经 context store 读:锚点二元组、summary 投影、messages 行(ctx_store None = InMemory
     单测形态,跳过 DB 直取全空 snapshot——行为正确性不依赖 DB);真实 store 形态下
     `summary_upto is None` 归一为 0(不落库,首段摘要落地才写真实锚点)——修掉死锁;
  2. D2 三段对齐 checkpoint(state.messages)与 DB 行 → 匹配前缀/DB 超前尾/in-flight 起点
     (对齐/切层/渲染/降级判定/触发判定全是 assemble 纯函数,本节点只做 I/O 编排);
  3. 按锚点切层拼 model_history(层 2 半压渲染 + 层 1 原文 + in-flight 收尾);
  4. 降级:assemble 判定 layer1_from_new 非 None → save_layer1_from 持久化新锚点,并打
     D17 降级行「层1 降级 X→Y」(X = 降级前锚点,None 记 0;Y = 新锚点);
  5. 触发:batch_text 非 None 且注入 summarizer → kick_off 起后台摘要(old_summary =
     降级前投影,est_tokens = 层 2 渲染 tokens,layer2_budget = 预算层 2)。单飞守卫/
     超时/D17 五态留痕全归 Summarizer,本节点不重复记 summary 行;summarizer None =
     静默跳过(单测形态);
  6. 拼装三键入 state 并打一行 [ctx:assemble] INFO(锚点边界/两层 tokens/降级/触发)。

best-effort 退化契约(同预处理纪律,绝不向图抛异常):store 读/写、摘要触发任一环节
异常只 warn 不上抛——store 读失败整体兜底返回三键空值(ctx_summary=""/model_history=
[]/ctx_meta={}),本轮对话照常走完;锚点落库/摘要触发失败只 warn,本轮已按降级后投影
组装,下轮自愈(锚点未动可重触发)。预算在工厂闭包算一次(compute_history_budget),
节点热路径零重复计算。
"""
import logging
from dataclasses import replace

from langchain_core.runnables import RunnableConfig

from app.core.config import Settings
from app.graph.state import ChatGraphState
from app.services.context_assembler import assemble
from app.services.context_budget import compute_history_budget
from app.services.context_store import ContextSnapshot, ContextStore
from app.services.summarizer import Summarizer

logger = logging.getLogger(__name__)


def make_assemble_ctx(ctx_store: ContextStore | None, settings: Settings,
                      summarizer: Summarizer | None):
    """assemble_ctx 节点工厂(闭包注入 context store + settings + summarizer)。

    ctx_store None = InMemory 单测形态:跳过 DB,直取全空 snapshot(全量层 1 退化,
    spec §4-6);summarizer None = 同款不触发(静默);预算只在闭包里算一次。"""
    budget = compute_history_budget(settings)

    async def assemble_ctx(state: ChatGraphState, config: RunnableConfig) -> dict:
        thread_id = config["configurable"].get("thread_id")
        try:
            # §4-1 读快照:无 store(InMemory 单测形态)跳过 DB,直取全空 snapshot
            if ctx_store is None:
                snapshot = ContextSnapshot(summary_upto=None, layer1_from=None, summary="", rows=[])
            else:
                snapshot = await ctx_store.load_context(thread_id)
                if snapshot.summary_upto is None:
                    # 新会话死锁修复:summary_upto = NULL 无人初始化,而 _demote_turns 见
                    # None 就整体跳降级 → layer1_from 永不落库 → 层 2 永不存在 → 摘要
                    # 触发条件永远不成立 → summary_upto 永远 NULL(实测 53 轮零降级)。
                    # 装配视角归一为 0 = 「尚未压过任何摘要」:msg_id 是 BIGINT 从 1 起,
                    # 0 作为左开区间下界让首轮起的所有行都落在 (0, layer1_from] 的层 2,
                    # 级联得以起步。每轮幂等,不落库——真锚点由首段摘要 append_summary
                    # 推进;ctx_store None(InMemory 退化形态)不归一,退化语义逐字不变。
                    snapshot = replace(snapshot, summary_upto=0)
            # §4-2/3 对齐 + 切层 + 降级/触发判定(spec §4-2~5,纯函数)
            result = assemble(list(state.get("messages") or []), snapshot, budget)
            # §4-4 降级落锚(best-effort):只挪锚点不搬数据;失败 warn,本轮照用降级后投影,
            # 下轮锚点未动可重降级(自愈)
            if result.layer1_from_new is not None:
                if ctx_store is not None:
                    try:
                        await ctx_store.save_layer1_from(thread_id, result.layer1_from_new)
                    except Exception as exc:  # noqa: BLE001 — best-effort,见模块 docstring
                        logger.warning("[ctx:assemble] 层1 降级锚点落库失败(不影响本轮) "
                                       "thread=%s: %s", thread_id, exc, exc_info=True)
                logger.info("[ctx:assemble] 层1 降级 %s→%s",
                            snapshot.layer1_from if snapshot.layer1_from is not None else 0,
                            result.layer1_from_new)
            # §4-5 后台摘要(单飞/超时/五态留痕归 Summarizer,节点不重复记 summary 行)
            if result.batch_text is not None and summarizer is not None:
                try:
                    summarizer.kick_off(thread_id, result.batch_text,
                                        result.batch_from, result.batch_upto,
                                        old_summary=snapshot.summary,
                                        est_tokens=result.ctx_meta["layer2_tokens"],
                                        layer2_budget=budget.layer2)
                except Exception as exc:  # noqa: BLE001 — best-effort,见模块 docstring
                    logger.warning("[ctx:assemble] 摘要触发失败(不影响本轮) thread=%s: %s",
                                   thread_id, exc, exc_info=True)
            # §4-6 三键入 state + 观测行(边界/两层 tokens/降级/触发一行说尽)
            meta = result.ctx_meta
            logger.info("[ctx:assemble] thread=%s 层界(summary_upto=%s, layer1_from=%s) "
                        "层1=%s token 层2=%s token 降级=%s 摘要触发=%s",
                        thread_id, meta.get("summary_upto"), meta.get("layer1_from"),
                        meta.get("layer1_tokens"), meta.get("layer2_tokens"),
                        meta.get("demoted"), meta.get("summary_fired"))
            return {"ctx_summary": result.ctx_summary,
                    "model_history": result.model_history,
                    "ctx_meta": result.ctx_meta}
        except Exception as exc:  # noqa: BLE001 — 绝不向图抛异常(预处理同款纪律)
            # 退化值不是 []:model_history 喂 agent 与本轮问题同源(agent 不再单独重建
            # 本轮 Human),给空列表等于让模型裸 [System] 答非所问。checkpoint 全量历史
            # 的尾条就是本轮 Human,原样兜底即可;ctx_summary/ctx_meta 保持空值。
            logger.warning("[ctx:assemble] 上下文组装失败,退化为 checkpoint 全量历史 thread=%s: %s",
                           thread_id, exc, exc_info=True)
            return {"ctx_summary": "", "model_history": list(state.get("messages") or []),
                    "ctx_meta": {}}

    return assemble_ctx
