# tests/test_jobs_runner.py
"""JobRunner:白名单/串行/日志环形缓冲/失败态/最近作业视图(API 面见 test_jobs_api)。"""
import asyncio

import pytest

from app.core.config import Settings
from app.core.jobs import JobBusyError, JobNotFound, JobRunner, build_default_registry


async def wait_done(runner: JobRunner, job_id: str, timeout: float = 2.0) -> dict:
    """轮询辅助:等到作业收尾(done/failed);超时 AssertionError 防测试假卡死。"""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        job = runner.get(job_id)
        if job and job["status"] in ("done", "failed"):
            return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"作业 {job_id} 未在 {timeout}s 内收尾")


# ── fake 作业(平凡 callable,任务书钉死的三件套;API 测试文件复用)──
async def noop(params):
    print("ok")


async def sleeper(params):
    await asyncio.sleep(0.3)


async def boom(params):
    raise ValueError("炸了")


def _gate_job():
    """可精确控时的假长作业:started 置位即已进入作业体(串行锁必被占住),release 放行才收尾。

    比 sleeper+sleep(0) 确定性:create_task 不立刻执行,靠 sleep 凑时序有竞态,事件不猜。
    """
    started, release = asyncio.Event(), asyncio.Event()

    async def gated(params):
        started.set()
        await release.wait()

    return gated, started, release


def _runner(**jobs) -> JobRunner:
    return JobRunner({"noop": noop, "sleeper": sleeper, "boom": boom, **jobs})


async def test_unknown_name_rejected():
    # 白名单:注册表之外的名字一律拒(前端只传名字,传不进任何命令片段)
    runner = _runner()
    assert runner.names() == ["boom", "noop", "sleeper"]  # 可用名单,排序输出
    with pytest.raises(JobNotFound):
        await runner.start("rm -rf /", {})
    assert issubclass(JobNotFound, KeyError)    # 类型契约:路线层据此转 404
    assert issubclass(JobBusyError, RuntimeError)  # → 409


async def test_serial_execution_conflict():
    """长作业运行中再 start → JobBusyError;收尾后锁释放可再跑(轮次闸非一次性闸)。"""
    gated, started, release = _gate_job()
    runner = _runner(gated=gated)
    first = await runner.start("gated")
    await started.wait()  # 作业体已进入 → 串行锁必被占住
    with pytest.raises(JobBusyError):
        await runner.start("noop")
    release.set()
    assert (await wait_done(runner, first))["status"] == "done"
    again = await runner.start("noop")
    assert (await wait_done(runner, again))["status"] == "done"


async def test_log_captured_and_status_transitions(capsys):
    """running → done;print 进日志缓冲;返回值入日志;params 透传;输出仍回显真 stdout。"""
    seen: dict = {}

    async def talker(params):
        seen.update(params)
        print("第一行")
        print("")  # 空行不进缓冲(_Tee 跳过)
        return {"n": 3}

    runner = JobRunner({"talker": talker})
    job_id = await runner.start("talker", {"k": "v"})
    running = runner.get(job_id)
    assert running["status"] == "running"  # start 即登记
    assert running["started_at"] and running["finished_at"] is None
    job = await wait_done(runner, job_id)
    assert job["status"] == "done"
    assert job["name"] == "talker" and job["error"] is None
    assert seen == {"k": "v"}  # params 原样透传给 callable
    assert job["log"] == ["第一行", "[return] {'n': 3}"]  # 空行被跳过;返回值以 [return] 行入日志
    assert job["finished_at"]
    assert "第一行" in capsys.readouterr().out  # _Tee 回显:作业输出仍可见于真 stdout,不是吞掉


async def test_failed_job_records_error():
    """作业抛异常 → status=failed,error 含异常摘要,[error] 行入日志,进程不崩。"""
    runner = _runner()
    job_id = await runner.start("boom")
    job = await wait_done(runner, job_id)
    assert job["status"] == "failed"
    assert job["error"] == "ValueError: 炸了"
    assert f"[error] {job['error']}" in job["log"]
    assert job["finished_at"]
    ok = await runner.start("noop")  # 失败不占死锁:后续作业照常可跑(锁随 with 退出释放)
    assert (await wait_done(runner, ok))["status"] == "done"


async def test_log_ring_buffer_maxlen():
    """>500 行只留最后 500(deque maxlen 截断,缺省 max_log=500)。"""
    calls: list[int] = []

    async def chatty(params):
        for i in range(1, 601):
            print(f"line-{i}")
            calls.append(i)

    runner = JobRunner({"chatty": chatty})
    job_id = await runner.start("chatty")
    job = await wait_done(runner, job_id)
    assert len(calls) == 600  # 作业本体跑满,截断只发生在缓冲侧
    assert len(job["log"]) == 500
    assert job["log"][0] == "line-101"  # 前 100 行被挤出
    assert job["log"][-1] == "line-600"


async def test_max_jobs_evicts_oldest_terminal():
    """终态作业超 max_jobs 按最旧淘汰:上限 2 跑完 3 个 → 最早的查不到;running 不参与淘汰。"""
    runner = JobRunner({"noop": noop, "boom": boom}, max_jobs=2)
    first = await runner.start("noop")
    await wait_done(runner, first)
    second = await runner.start("boom")
    await wait_done(runner, second)             # 终态恰 2 个,都在上限内
    assert runner.get(first) is not None
    third = await runner.start("noop")
    await wait_done(runner, third)              # 第 3 个进终态 → 最旧的 first 被淘汰
    assert runner.get(first) is None
    assert runner.get(second)["status"] == "failed"
    assert runner.get(third)["status"] == "done"
    assert [j["id"] for j in runner.list_jobs()] == [third, second]  # 列表视图同步收缩(新→旧)
    # 边界:max_jobs=0 时终态即产即清,但 running 作业自身仍可查(淘汰只在进终态时发生)
    runner0 = JobRunner({"noop": noop}, max_jobs=0)
    live = await runner0.start("noop")
    assert runner0.get(live)["status"] == "running"
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 2.0
    while loop.time() < deadline and runner0.get(live) is not None:
        await asyncio.sleep(0.01)  # 等淘汰(终态即删,wait_done 观察不到终态,故直等 None)
    assert runner0.get(live) is None


async def test_prune_never_evicts_running_or_queued():
    """淘汰只数终态:排队中的 running 作业绝不被 prune 逐出(突变「逐出任意最旧作业不管
    状态」会杀死同 tick 排队的作业——_run 取不到条目 KeyError,作业静默丢失)。

    max_jobs=1 + 两次同 tick start:start 无让位点(create_task 只调度不执行),第二个
    start 必在任一 _run 拿锁前过检 → 在串行锁上排队而非 409(start 注释里的良性竞态窗口,
    此处刻意利用)。排队项也用门控:零 await 的作业会与前一作业同轮循环跑完,
    其收尾 prune 会在轮询看到之前合法淘汰最旧终态项,断言时机就脏了(实测踩过)。
    """
    gated1, started1, release1 = _gate_job()
    gated2, started2, release2 = _gate_job()
    runner = JobRunner({"g1": gated1, "g2": gated2}, max_jobs=1)
    first = await runner.start("g1")
    queued = await runner.start("g2")    # 同 tick 第二发:排队等锁
    await started1.wait()                # 第一个作业体已进入 → 串行锁被占,queued 仍在等
    release1.set()
    assert (await wait_done(runner, first))["status"] == "done"
    # first 进终态已触发 prune:终态恰 1 ≤ max 1,谁都不淘汰——queued 条目必须原封不动
    assert runner.get(queued) is not None
    await started2.wait()                # queued 真的接棒跑起来(未被淘汰而静默丢失)
    assert runner.get(queued)["status"] == "running"
    release2.set()
    assert (await wait_done(runner, queued))["status"] == "done"
    assert runner.get(first) is None     # 此刻终态 2 > max 1:最旧的终态项才轮得到淘汰
    assert runner.get(queued) is not None  # 新鲜终态在上限内保留


async def test_list_jobs_recent_first_and_limit():
    """list_jobs:最近作业视图,新→旧,limit 截断,log 已列表化(可 JSON 化)。"""
    runner = _runner()
    ids = []
    for _ in range(3):
        ids.append(await runner.start("noop"))
        await wait_done(runner, ids[-1])
    listed = runner.list_jobs()
    assert [j["id"] for j in listed] == ids[::-1]  # 新→旧
    assert all(isinstance(j["log"], list) for j in listed)
    assert [j["id"] for j in runner.list_jobs(limit=2)] == ids[::-1][:2]
    assert runner.list_jobs(limit=0) == []
    assert runner.get("job-404") is None


# ── 默认注册表(ch09):飞轮兜底作业 ────────────────────────────────


def _stub_settings(**over) -> Settings:
    kwargs = {"_env_file": None,  # 封闭化:防仓库 .env 串味
              "llm_base_url": "https://x", "llm_api_key": "k", "llm_model": "m"}
    kwargs.update(over)
    return Settings(**kwargs)


async def test_registry_includes_flywheel_process(monkeypatch):
    """注册表含 flywheel-process:fake 会话/模型跑一次 → limit 透传、返回统计 dict。

    闭包内自建 FlywheelProcessor(作业单飞实例),所以按 test_flywheel 同款打桩:
    get_chat_model 换假模型(空表零外呼)、flywheel 模块的 LowConfidenceRepo 换假仓储。
    """
    from app.core import jobs as jobs_mod

    seen: dict = {}

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class FakeLowConfRepo:
        def __init__(self, session):
            pass

        async def list_unmatched(self, limit=50):
            seen["limit"] = limit
            return []

    llm_calls: list[dict] = []

    def fake_get_chat_model(settings, temperature=None, model=None):
        llm_calls.append({"temperature": temperature, "model": model})
        return object()

    monkeypatch.setattr("app.services.flywheel.LowConfidenceRepo", FakeLowConfRepo)
    monkeypatch.setattr(jobs_mod, "get_chat_model", fake_get_chat_model)

    registry = build_default_registry(lambda: FakeSession(),
                                      _stub_settings(flywheel_model="fly-model"))
    job = registry["flywheel-process"]                   # 白名单在席(未知作业 404 的依据)
    assert llm_calls == []                               # 装配期零构造:模型只在作业运行时建(兜底路径)

    stats = await job({"limit": 7})
    assert stats == {"processed": 0, "merged": 0, "created": 0, "skipped": 0}
    assert seen["limit"] == 7                            # params["limit"] 原样进 process_pending
    assert llm_calls == [{"temperature": 0, "model": "fly-model"}]  # 作业内自建低温模型

    await job({})                                        # 缺省 limit=20
    assert seen["limit"] == 20


async def test_registry_reuses_injected_flywheel_instance(monkeypatch):
    """生产装配注入的单例处理器被作业直接复用(spec D12:触发与作业同实例、同一把单飞锁)。

    注入后作业路径不得再构造兜底实例(模型构造零调用),process_pending 转发到注入件。
    """
    from app.core import jobs as jobs_mod

    class InjectedProcessor:
        def __init__(self):
            self.limits: list[int] = []

        async def process_pending(self, limit=20):
            self.limits.append(limit)
            return {"processed": 0, "merged": 0, "created": 0, "skipped": 0}

    def boom_get_chat_model(*args, **kwargs):
        raise AssertionError("注入单例后不应再构造飞轮模型")

    monkeypatch.setattr(jobs_mod, "get_chat_model", boom_get_chat_model)
    injected = InjectedProcessor()
    registry = build_default_registry(object(), _stub_settings(), flywheel=injected)

    assert await registry["flywheel-process"]({"limit": 3}) == {
        "processed": 0, "merged": 0, "created": 0, "skipped": 0}
    assert injected.limits == [3]                        # 转发到注入件,不再自建第二个实例
