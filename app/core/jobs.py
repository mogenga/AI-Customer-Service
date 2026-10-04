# app/core/jobs.py
"""白名单作业运行器(ch04):前端只传作业名,传不进任何命令片段。

- 注册表:名字 → 异步 callable(params: dict) -> None;callable 由装配层用闭包绑依赖
- 全局串行(asyncio.Lock):同时只跑一个,占用时 JobBusyError(前端 409)——
  作业多为分钟级重活且共享 stdout 重定向,串行换确定性
- 日志:redirect_stdout 进环形缓冲(maxlen=500)并回显真 stdout;内存态,重启即清
  (产物/落库才是真相,作业状态不是)
"""
import asyncio
import contextlib
import io
import sys
import traceback
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any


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
        self, registry: dict[str, Callable[[dict], Awaitable[Any]]], max_log: int = 500
    ) -> None:
        self._registry, self._lock = registry, asyncio.Lock()
        self._jobs: dict[str, dict] = {}
        self._bg: set[asyncio.Task] = set()  # fire-and-forget 任务的强引用,防被 GC
        self._seq = 0
        self._max_log = max_log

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
