# app/core/jobs.py
"""白名单作业运行器(ch04):前端只传作业名,传不进任何命令片段。

- 注册表:名字 → 异步 callable(params: dict) -> Any;callable 由装配层用闭包绑依赖
  (默认注册表工厂 build_default_registry 也住在本文件,不另开 job_registry.py)
- 全局串行(asyncio.Lock):同时只跑一个,占用时 JobBusyError(前端 409)——
  作业多为分钟级重活且共享 stdout 重定向,串行换确定性
- 全局重定向边界:redirect_stdout 是 app 进程全局——作业运行期间任何同 loop 代码的
  print 都会进该作业的日志环;串行锁只隔离作业与作业,不隔离作业与请求处理
- 日志:redirect_stdout 进环形缓冲(maxlen=500)并回显真 stdout;内存态,重启即清
  (产物/落库才是真相,作业状态不是)
- 保留上限:max_jobs(默认 100)——终态作业超出按最旧淘汰(running 永不淘汰)
"""
import asyncio
import contextlib
import io
import sys
import traceback
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.llm import get_chat_model
from app.jobs.build_knowledge import main as build_knowledge_main
from app.jobs.eval_trend import run_eval_trend
from app.jobs.mine_qa import mine_once as mine_qa_once
from app.jobs.seed_conversations import main as seed_conversations_main
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.knowledge.embeddings import get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.services.flywheel import FlywheelProcessor
from evals.run_rag_eval import main as run_rag_eval_main

DATA_DIR = Path("data/knowledge")


class JobNotFound(KeyError):
    """作业名不在白名单(路线层转 404)。"""


class JobBusyError(RuntimeError):
    """已有作业在跑(全局串行;路线层转 409)。"""


class _Tee(io.TextIOBase):
    """stdout 分流:增量行进环形缓冲,原文照旧回显真终端。"""

    def __init__(self, ring: deque, echo: io.TextIOBase) -> None:
        self.ring, self.echo = ring, echo

    def write(self, s: str) -> int:
        for line in s.splitlines():  # 空行跳过,增量行进缓冲
            if line.strip():
                self.ring.append(line)
        return self.echo.write(s) or len(s)  # 同时回显终端


class JobRunner:
    def __init__(
        self,
        registry: dict[str, Callable[[dict], Awaitable[Any]]],
        max_log: int = 500,
        max_jobs: int = 100,
    ) -> None:
        self._registry, self._lock = registry, asyncio.Lock()
        self._jobs: dict[str, dict] = {}
        self._bg: set[asyncio.Task] = set()  # fire-and-forget 任务的强引用,防被 GC
        self._seq = 0
        self._max_log = max_log
        self._max_jobs = max_jobs

    def names(self) -> list[str]:
        return sorted(self._registry)

    async def start(self, name: str, params: dict | None = None) -> str:
        if name not in self._registry:
            raise JobNotFound(name)
        # 良性竞态(接受,不加双检):locked() 检查与 _run 真正拿锁之间无原子性,两个并发
        # start 可能都过检、随后在 _run 处串行排队而非 409——语义只会更宽松(排队跑完),
        # 不会更危险;前端少见并发双击即可。
        if self._lock.locked():
            raise JobBusyError(f"作业 {name} 无法启动:已有作业在跑")
        self._seq += 1
        job_id = f"job-{self._seq}"
        self._jobs[job_id] = {"id": job_id, "name": name, "status": "running",
                              "log": deque(maxlen=self._max_log),
                              "started_at": datetime.now().isoformat(timespec="seconds"),
                              "finished_at": None, "error": None}
        task = asyncio.create_task(self._run(job_id, name, dict(params or {})))
        self._bg.add(task)  # 无强引用的任务可能在执行中被 GC
        task.add_done_callback(self._bg.discard)
        return job_id

    async def _run(self, job_id: str, name: str, params: dict) -> None:
        job = self._jobs[job_id]
        async with self._lock:
            # echo 必须取重定向前的 stdout 引用:redirect_stdout 换掉的是 sys.stdout 的引用,
            # _Tee 构造时拿到的得是原终端那个对象(此行在 with 之前,顺序不可动)
            ring, echo = job["log"], sys.stdout
            try:
                # redirect_stdout 是同步上下文管理器:单线程事件循环内包 await 安全,
                # 且全局串行锁保证并发作业不交叉重定向
                with contextlib.redirect_stdout(_Tee(ring, echo)):
                    result = await self._registry[name](params)
                job["status"] = "done"
                if result is not None:  # 返回值入日志(mine_once 等作业的结果摘要)
                    job["log"].append(f"[return] {result}")
            except Exception as exc:  # noqa: BLE001 — 作业失败是状态不是崩溃
                job["status"], job["error"] = "failed", f"{type(exc).__name__}: {exc}"
                job["log"].append(f"[error] {job['error']}")
                traceback.print_exc()  # 完整栈进终端(ring 里只留摘要行)
            finally:
                job["finished_at"] = datetime.now().isoformat(timespec="seconds")
                self._prune_finished()

    def _prune_finished(self) -> None:
        """终态作业保留上限:超出 max_jobs 按最旧淘汰(ids 有序,dict 插入序天然可排)。

        只在作业进入终态时调用(fire-and-forget 任务内):start 只在锁外新增 running 项,
        本函数只删终态项,两类写不交叉,无并发竞争面;running 项永不入候选。
        """
        terminal = [jid for jid, j in self._jobs.items() if j["status"] != "running"]
        for jid in terminal[: max(len(terminal) - self._max_jobs, 0)]:
            del self._jobs[jid]

    def get(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        # 浅拷贝 + deque 换 list:字段不被外部改,且可 JSON 化(API 直接回)
        return {**job, "log": list(job["log"])}

    def list_jobs(self, limit: int = 20) -> list[dict]:
        """最近作业视图(新→旧);limit<=0 返回空。"""
        if limit <= 0:
            return []
        recent = list(self._jobs)[-limit:]  # dict 保插入序(即启动序)
        return [self.get(jid) for jid in reversed(recent)]


# ── 默认注册表工厂(T12):/kb 五直调端点的作业化收口,spec §7「不留第二入口」 ──

def build_default_registry(
    session_factory, settings, *, embedder=None, store: KnowledgeVectorStore | None = None,
    flywheel: FlywheelProcessor | None = None,
) -> dict[str, Callable[[dict], Awaitable[Any]]]:
    """七个白名单闭包(四 kb 作业 + T16 的 eval-rag 评估主程序 + ch09 飞轮兜底
    + ch09 T12 的 eval-trend 趋势轮次)。

    依赖注入两档:
    - embedder/store 注入(测试 fake)→ build-knowledge 以 deps_for_test 钉死全套依赖
      (不另建引擎、不碰生产集合),mine-qa/vectorize 直接用注入件;
    - 缺省(生产)→ 懒构造(首调才建 SiliconFlow embedder 与 Milvus store,装配期零外呼),
      build-knowledge 传 deps_for_test=None 让 main 现场自建(与 CLI 同一函数)。

    params 各闭包只读白名单字段(rebuild/limit/triggered_by),其余忽略。eval-rag 的 main 自建引擎外的全部
    依赖(embedder/store/双模型),只收 session_factory(生产形态用 app 那个,main 内部
    不 dispose 注入件);返回 0/1 退出码进日志环([return] 行:0 全份 / 1 半份产物)。
    eval-trend 的 triggered_by 缺省「手动」(POST /api/jobs 不带参即手动作业;定时器显式传
    「定时」),非法值由 run_eval_trend 抛 ValueError → 作业 failed。
    flywheel(T7)注入 main 里落池即触发的那份单例处理器(spec D12:触发与作业共用 ONE
    instance 与同一把单飞锁);缺省(None,测试/独立跑)才在作业内自建兜底实例
    (模型对象构造零外呼,首次标准化/查重才用上)。
    """
    state: dict = {"embedder": embedder, "store": store}

    def _real_deps():
        """懒构造(首调缓存):同 routes_kb._real_deps 形态,装配期不依赖 SiliconFlow/Milvus 在线。"""
        if state["embedder"] is None:
            state["embedder"] = get_embedder(settings)
        if state["store"] is None:
            from pymilvus import AsyncMilvusClient
            state["store"] = KnowledgeVectorStore(
                AsyncMilvusClient(settings.milvus_uri),
                settings.milvus_collection, settings.embed_dim,
            )
        return state["embedder"], state["store"]

    async def build_knowledge_job(params: dict) -> None:
        # deps_for_test 仅在 fake embedder/store 都注入(测试)时传:生产路径 None 让
        # build_knowledge.main 现场建引擎与生产集合(main 的卫语句语义,防误 drop 生产集合)
        deps = None
        if embedder is not None and store is not None:
            deps = VectorizeDeps(
                session_factory=session_factory, store=store, embedder=embedder,
                dim=settings.embed_dim, batch_size=settings.embed_batch_size,
            )
        await build_knowledge_main(data_dir=DATA_DIR,
                                   rebuild=bool(params.get("rebuild", False)),
                                   deps_for_test=deps)

    async def seed_conversations_job(params: dict) -> None:
        await seed_conversations_main()

    async def mine_qa_job(params: dict) -> dict:
        embedder_, store_ = _real_deps()
        await store_.ensure_collection()
        return await mine_qa_once(session_factory, store_, settings.mine_batch_sessions)

    async def vectorize_job(params: dict) -> dict:
        embedder_, store_ = _real_deps()
        await store_.ensure_collection()
        n = await run_phase_b(VectorizeDeps(
            session_factory=session_factory, store=store_, embedder=embedder_,
            dim=settings.embed_dim, batch_size=settings.embed_batch_size,
        ))
        return {"vectorized": n, "collection": store_.collection}

    async def eval_rag_job(params: dict) -> int:
        # 无参 callable:params 空对象;产物落 data/rag_eval.json 才是真相,返回码只进日志
        return await run_rag_eval_main(session_factory=session_factory)

    async def eval_trend_job(params: dict) -> dict:
        # 定时器与手动共用本入口(params 只读 triggered_by);趋势行落 eval_runs 才是真相
        return await run_eval_trend(session_factory, settings,
                                    triggered_by=params.get("triggered_by", "手动"))

    async def flywheel_process_job(params: dict) -> dict:
        # 优先用注入的单例(生产:落池触发与作业同实例、同一把单飞锁);缺省才自建兜底
        processor = flywheel
        if processor is None:
            processor = FlywheelProcessor(
                session_factory, get_chat_model(
                    settings, temperature=0, model=settings.flywheel_model or None), settings)
        return await processor.process_pending(limit=int(params.get("limit", 20)))

    return {
        "build-knowledge": build_knowledge_job,
        "seed-conversations": seed_conversations_job,
        "mine-qa": mine_qa_job,
        "vectorize": vectorize_job,
        "eval-rag": eval_rag_job,
        "eval-trend": eval_trend_job,
        "flywheel-process": flywheel_process_job,
    }
