# app/jobs/eval_trend.py
"""ch09 T12 评估趋势作业:跑一轮轻量趋势评估 → 落 eval_runs 一行 → 返回摘要。

与 ch04 全量评估(evals/run_rag_eval.py)的分工:趋势只跑生产策略(hybrid_rerank)、
只跑四个可答桶、只要 Recall@5 / MRR / Faithfulness——分钟级以内,可定时跑;四策略对比
报告仍归 make eval-rag。指标口径直接复用 ch04 的纯函数,不另立一套聚合。

触发来源(triggered_by)与 eval_runs 的 ENUM 逐字一致,只认「手动」「定时」:
手动 = POST /api/jobs {"name": "eval-trend"};定时 = 定时器带 params {"triggered_by": "定时"}
经同一作业入口跑(全局串行锁天然与手动作业互斥)。定时循环本体是 run_eval_trend_timer,
任务创建/取消归 app/main.py 的 lifespan(仅生产形态且 eval_interval_hours > 0 时启动)。
"""
import asyncio
import logging

from app.repositories.review_queue import EvalRunRepo
from evals.run_rag_eval import run_trend

logger = logging.getLogger(__name__)

__all__ = ["TRIGGERED_BY", "run_eval_trend", "run_eval_trend_timer"]

TRIGGERED_BY = ("手动", "定时")


async def run_eval_trend(session_factory, settings, *, triggered_by: str) -> dict:
    """跑一轮趋势并落表;返回 {"id", "recall_at_k", "mrr", "faithfulness", "detail"}。

    全检索与全生成都失败时 run_trend 抛 RuntimeError——作业失败、不写表,绝不把
    一片 0.00 当「指标掉到零」写进趋势线。settings 用于日志横幅(与 main() 同款注明
    本轮模型),趋势依赖由 run_trend 按生产形态自建。
    """
    if triggered_by not in TRIGGERED_BY:
        raise ValueError(f"triggered_by 只认 {TRIGGERED_BY}: {triggered_by!r}")
    print(f"[eval-trend] 开始(触发={triggered_by};llm={settings.llm_model} "
          f"judge={settings.judge_model or settings.llm_model})", flush=True)
    trend = await run_trend(session_factory)
    metrics = {"recall_at_k": trend["recall_at_k"], "mrr": trend["mrr"],
               "faithfulness": trend["faithfulness"], "detail": trend["detail"]}
    async with session_factory() as s:
        run_id = await EvalRunRepo(s).insert(
            triggered_by=triggered_by, dataset_size=trend["dataset_size"], metrics=metrics)
    print(f"[eval-trend] 已落表 #{run_id}(dataset_size={trend['dataset_size']} "
          f"skipped={trend['skipped']}):recall_at_k={metrics['recall_at_k']} "
          f"mrr={metrics['mrr']} faithfulness={metrics['faithfulness']}", flush=True)
    return {"id": run_id, **metrics}


async def run_eval_trend_timer(job_runner, interval_hours: float) -> None:
    """定时循环:睡满间隔 → 经 JobRunner 触发 eval-trend(带 triggered_by=定时)。

    作业串行锁被占时 JobBusyError 只记 INFO 跳过本轮(定时与手动撞车是正常态,不是故障);
    其他异常记 WARNING 后继续下一轮。这里接住的只有 `start` 的**启动期**错误——它建完
    任务就返回,作业体内的上游失败由 JobRunner 记进作业状态(failed + 日志环),不会回到
    定时器;所以定时器本身不会因一轮评估跑挂而停摆。
    CancelledError 是 BaseException,不会被 except Exception 吞掉——关停取消自然穿透。
    """
    from app.core.jobs import JobBusyError   # 函数内导入:core.jobs 顶层 import 本模块(反向依赖)

    while True:
        await asyncio.sleep(interval_hours * 3600)
        try:
            await job_runner.start("eval-trend", {"triggered_by": "定时"})
        except Exception as exc:  # noqa: BLE001 — 单轮失败不拖停定时器
            if isinstance(exc, JobBusyError):
                logger.info("[eval-trend] 定时触发跳过:%s", exc)
            else:
                logger.warning("[eval-trend] 定时触发失败:%s: %s", type(exc).__name__, exc)
