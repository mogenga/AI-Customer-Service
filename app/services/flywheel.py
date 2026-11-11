# app/services/flywheel.py
"""数据飞轮处理器(spec D12–D14):落池原话 → 标准化 → 查重 → 待审队列归并。

流水线(每条 low_confidence_questions 行):
  读行 → normalize_question(标准 FAQ 问题, 示例答案)→ 与队列全部状态候选查重
  → 命中:occurrence_count += 1,状态不变(驳回即终审不复活);未命中:新建「待审」行
  → 两步写在同一 session 一次提交,原话行回写 matched_review_id。

失败语义:模型坏输出(不可解析/字段不合格)重试一次,标准化再坏降级为「原话截断 512 字、
示例答案 None」照常入队(D13);查重再坏、上游异常、duplicate_id 不在候选集(幻觉)则
WARN 且 matched_review_id 留 NULL,该条下轮重试(D14)。幻觉 id 绝不按「新建」处理——那会
喂出重复缺口。

触发:on_new 由落池 sink 的 on_new 回调同步调用(sink 在 async 请求内),不阻塞地起
后台任务;单飞锁防并发叠跑;无运行中事件循环时 no-op。process_pending 供作业兜底补跑,
进程内 attempts 计数让连续失败 3 次的行不再反复烧钱(重启清零)。
"""
import asyncio
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.llm import get_chat_model
from app.knowledge.query_rewrite import parse_json_object
from app.prompts.flywheel import DEDUP_SYSTEM_PROMPT, NORMALIZE_SYSTEM_PROMPT
from app.repositories.low_confidence import LowConfidenceRepo
from app.repositories.review_queue import ReviewQueueRepo

__all__ = ["FlywheelProcessor", "dedup_question", "normalize_question"]

logger = logging.getLogger("app.services.flywheel")

FALLBACK_MAX_CHARS = 512        # normalized_question 列宽:降级原话截断到此长度
MAX_CONSECUTIVE_FAILURES = 3    # 进程内连续失败达到该次数 → 跳过名单(ERROR 留痕)
_CANDIDATE_LIMIT = 50           # 查重候选窗口(spec D14 固定 50 条)
ALREADY_LINKED = "already_linked"   # 并发路径已归并该行:本任务无事可做,不算失败
LINK_LOST = "link_lost"             # 条件回写丢竞态:行已被并发路径归并,本轮计 skipped


def _parse_normalized(data: dict) -> tuple[str, str | None]:
    """校验标准化输出;不合格抛 ValueError 走重试/降级,不把坏值写进队列。"""
    raw_q, raw_a = data.get("normalized_question"), data.get("example_answer")
    question = raw_q.strip() if isinstance(raw_q, str) else ""
    if not question:
        raise ValueError("normalized_question 为空或非字符串")
    if len(question) > FALLBACK_MAX_CHARS:
        raise ValueError(f"normalized_question 超列宽 {len(question)} > {FALLBACK_MAX_CHARS}")
    answer = raw_a.strip() if isinstance(raw_a, str) else ""
    return question, (answer or None)


async def normalize_question(llm: BaseChatModel,
                             raw_question: str) -> tuple[str, str | None]:
    """用户原话 → (标准 FAQ 问题, 示例答案)。

    坏输出重试一次,再坏降级 (`原话截断 512 字`, None) 并 WARN,本函数不因坏输出抛出。
    上游异常(网络/鉴权)不在此吞:上抛给处理器,该条留 NULL 下轮重试——坏输出能降级,
    连不上模型不能假装标准化过。
    """
    messages = [SystemMessage(content=NORMALIZE_SYSTEM_PROMPT),
                HumanMessage(content=raw_question)]
    last_exc: ValueError | None = None
    for _ in range(2):
        msg = await llm.ainvoke(messages)
        try:
            return _parse_normalized(parse_json_object(msg.text))
        except ValueError as exc:
            last_exc = exc
    logger.warning("飞轮标准化降级 normalize_fallback raw=%r: %s", raw_question, last_exc)
    return raw_question[:FALLBACK_MAX_CHARS], None


async def dedup_question(llm: BaseChatModel, normalized_question: str,
                         candidates: list[dict]) -> int | None:
    """标准问题 vs 候选(全部状态)→ 模型给的命中 id 或 None。

    candidates 由调用方转成 [{"id": int, "normalized_question": str}];空候选不调用本函数。
    id 是否真在候选集由调用方核验(越界 = 幻觉,按失败处理)——本函数只做解析。
    坏输出重试一次,再坏 / 缺 duplicate_id 键 / duplicate_id 非 int|None → 抛 ValueError。
    缺键不是「无重复」:坏输出若当 None 会新建重复缺口(D14),必须走重试/留 NULL。
    """
    lines = "\n".join(f"{c['id']}. {c['normalized_question']}" for c in candidates)
    messages = [SystemMessage(content=DEDUP_SYSTEM_PROMPT),
                HumanMessage(content=f"【标准问题】{normalized_question}\n【候选】\n{lines}")]
    last_exc: ValueError | None = None
    for _ in range(2):
        msg = await llm.ainvoke(messages)
        try:
            data = parse_json_object(msg.text)
            if "duplicate_id" not in data:
                raise ValueError(f"输出缺 duplicate_id 键: {sorted(data)}")
            raw_id = data["duplicate_id"]
            if raw_id is None:
                return None
            # bool 是 int 子类:JSON true 不得当 id=1
            if isinstance(raw_id, int) and not isinstance(raw_id, bool):
                return raw_id
            raise ValueError(f"duplicate_id 非整数: {raw_id!r}")
        except ValueError as exc:
            last_exc = exc
    raise ValueError(f"查重输出两次均不可用: {last_exc}")


class FlywheelProcessor:
    """飞轮单例(spec D12):生产装配 ONE instance,落池即触发与作业兜底共用同实例与单飞锁。

    build_default_registry 的 `flywheel=` 缺省(测试/独立跑)会自建兜底实例;跨实例
    不共享单飞锁,靠 `matched_review_id` 的条件回写(赢家唯一)保证不重复计数/不建重复行。
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession],
                 llm: BaseChatModel | None, settings: Settings) -> None:
        self._session_factory = session_factory
        self._llm = llm if llm is not None else get_chat_model(
            settings, temperature=0,
            model=settings.flywheel_model or settings.llm_model)   # D13:空取 llm_model
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()   # 强引用防 GC
        self._deferred: set[int] = set()          # 持锁期间被 on_new 挡下的行,锁释放后补做
        self.attempts: dict[int, int] = {}        # 进程内连续失败计数(重启清零)

    def on_new(self, row_id: int) -> None:
        """落池回调:起后台任务;无运行中事件循环 → no-op。

        单飞锁被占时不丢触发:记入 _deferred,由持锁者收尾(或下次 process_pending)补做。
        持有者只处理自己那条 row_id,不能替别的行「覆盖」。
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._lock.locked():
            self._deferred.add(row_id)
            logger.warning("飞轮 on_new 延后 row_id=%s:已有处理在跑,锁释放后补做", row_id)
            return
        task = asyncio.create_task(self.process_one(row_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def process_one(self, row_id: int) -> bool:
        """处理一条落池行;True = 已归并/新建并回写(含已被并发路径处理),False = 跳过留 NULL。"""
        return await self._run_guarded(row_id) is not None

    async def _run_guarded(self, row_id: int) -> str | None:
        """单飞锁内跑一条,锁外补做延后行;返回本条的结果。"""
        result = await self._run_locked(row_id)
        await self._drain_deferred()
        return result

    async def _drain_deferred(self) -> None:
        """补做持锁期间被 on_new 延后的行(锁外循环,直到延后集合清空)。

        与 process_one 同款单飞:_run_locked 各自抢锁串行;失败按 skip-list 计数。
        """
        while self._deferred:
            row_id = self._deferred.pop()
            if self.attempts.get(row_id, 0) >= MAX_CONSECUTIVE_FAILURES:
                continue
            outcome = await self._run_locked(row_id)
            if outcome is None:
                self._note_failure(row_id)
            else:
                self.attempts.pop(row_id, None)

    def _note_failure(self, row_id: int) -> None:
        self.attempts[row_id] = self.attempts.get(row_id, 0) + 1
        if self.attempts[row_id] == MAX_CONSECUTIVE_FAILURES:
            logger.error("飞轮行连续失败 %s 次,移入跳过名单 row_id=%s",
                         MAX_CONSECUTIVE_FAILURES, row_id)

    async def _run_locked(self, row_id: int) -> str | None:
        """单飞锁内跑一条,异常一律 WARN 并视为跳过。

        返回 "created" / "merged" / ALREADY_LINKED(读到已归并,本次无事可做)/
        LINK_LOST(回写丢竞态,计数已回滚)/ None(失败)。
        """
        async with self._lock:
            try:
                return await self._process_one_locked(row_id)
            except Exception as exc:    # noqa: BLE001 — 失败留 NULL 由作业重试
                logger.warning("飞轮处理失败 row_id=%s: %s", row_id, exc, exc_info=True)
                return None

    async def _process_one_locked(self, row_id: int) -> str | None:
        async with self._session_factory() as session:
            row = await LowConfidenceRepo(session).get(row_id)
            if row is None:
                logger.warning("飞轮处理失败 row_id=%s: 行不存在", row_id)
                return None
            if row.matched_review_id is not None:
                # on_new 任务与 process_pending 抢同一行:后来者别再累加一次计数
                logger.info("飞轮跳过 row_id=%s: 已归并到 review=%s",
                            row_id, row.matched_review_id)
                return ALREADY_LINKED
            raw = (row.original_question or row.raw_question or "").strip()
            candidates = [
                {"id": c.id, "normalized_question": c.normalized_question}
                for c in await ReviewQueueRepo(session).pending_candidates(_CANDIDATE_LIMIT)
            ]
        if not raw:     # 空原话无可入队;normalize 的降级路径会产出空串
            logger.warning("飞轮处理失败 row_id=%s: 原话为空", row_id)
            return None

        normalized, answer = await normalize_question(self._llm, raw)
        duplicate_id: int | None = None
        if candidates:      # 候选空 → 跳过查重外呼,直接新建(spec D14)
            duplicate_id = await dedup_question(self._llm, normalized, candidates)

        async with self._session_factory() as session:
            repo = ReviewQueueRepo(session)
            if duplicate_id is None:
                rid = await repo.create_and_link(
                    low_conf_id=row_id, normalized_question=normalized,
                    ai_suggested_answer=answer)
                if rid is None:
                    # 链接丢竞态(另一路径抢先归并该行):仓储已撤销刚建的行,按跳过计
                    logger.info("飞轮跳过 row_id=%s: 并发路径已归并", row_id)
                    return LINK_LOST
                logger.info("飞轮入队 row_id=%s → review=%s(新建)", row_id, rid)
                return "created"
            if duplicate_id not in {c["id"] for c in candidates}:
                # 幻觉 id:跳过留 NULL,绝不悄悄新建(会喂出重复缺口)
                logger.warning("飞轮查重幻觉 row_id=%s: duplicate_id=%s 不在候选集",
                               row_id, duplicate_id)
                return None
            linked = await repo.increment_and_link(low_conf_id=row_id, review_id=duplicate_id)
            if not linked:
                # 链接丢竞态:计数已随事务回滚,按跳过计(不重复累加)
                logger.info("飞轮跳过 row_id=%s: 并发路径已归并", row_id)
                return LINK_LOST
            logger.info("飞轮归并 row_id=%s → review=%s(命中)", row_id, duplicate_id)
            return "merged"

    async def process_pending(self, limit: int = 20) -> dict:
        """扫未归并行逐条处理;返回 {"processed","merged","created","skipped"}。

        连续失败达 3 次的行记 ERROR 进跳过名单,之后不再尝试(仍计入 skipped);
        成功即清零计数。读到已归并(ALREADY_LINKED)的行只计入 processed(不重复计
        merged/created);回写丢竞态(LINK_LOST)的行计入 skipped(计数已回滚)。
        """
        async with self._session_factory() as session:
            rows = await LowConfidenceRepo(session).list_unmatched(limit=limit)
        await self._drain_deferred()        # 先补做持锁期间延后的行
        stats = {"processed": 0, "merged": 0, "created": 0, "skipped": 0}
        for row in rows:
            if self.attempts.get(row.id, 0) >= MAX_CONSECUTIVE_FAILURES:
                stats["skipped"] += 1       # 跳过名单:不再外呼,但仍是本轮的未处理行
                continue
            outcome = await self._run_guarded(row.id)
            if outcome is None:
                self._note_failure(row.id)
                stats["skipped"] += 1
                continue
            self.attempts.pop(row.id, None)
            if outcome == LINK_LOST:        # 回写丢竞态:行已被别处归并,计跳过
                stats["skipped"] += 1
                continue
            stats["processed"] += 1
            if outcome != ALREADY_LINKED:   # 并发路径已计过一次,这里不重复计
                stats[outcome] += 1
        return stats
