# tests/test_summarizer.py
"""ch07 后台摘要器单测(Task 7):提示词契约 / 落表推进 / 单飞 skip / 失败留痕 / 超时即失败。

契约锚点:spec D5(单飞/超时/自愈)+ §5(摘要提示词,逐字)+ D17(日志五态逐字)。
fake LLM 用 BaseChatModel 子类(沿 tests/fakes.py 的假模型形态):固定回复 + 记录收到的
messages,可挂 asyncio.Event 门挡住不返回(测单飞)、可指定抛错(测 fail)、可挂长 sleep(测超时)。
store 一律 InMemoryContextStore——append_summary 的 seq/投影/锚点推进契约已由 test_context_store 验,
这里验的是摘要器对它的消费次序与留痕。
"""
import asyncio
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.core.config import Settings
from app.services.context_store import ContextRow, InMemoryContextStore
from app.services.summarizer import SUMMARY_SYSTEM_PROMPT, Summarizer

LOGGER_NAME = "app.services.summarizer"
BATCH = "用户:订单 1001 的耳机什么时候发货\n客服:已由顺丰发出,预计三天到"


class SummaryFakeLLM(BaseChatModel):
    """摘要器专用假模型:固定回复、记录 prompt;fail_with 非空则抛错,sleep_seconds 挂起,
    gate 非 None 则等 set 了才返回(单飞测试用「第一个任务还在跑」的占用形态)。"""

    reply: str = "用户问订单 1001 耳机发货,已告知顺丰三天到"
    seen: list = []
    fail_with: str = ""
    sleep_seconds: float = 0.0
    gate: object = None  # asyncio.Event | None;标注 object 避开 pydantic 任意类型校验

    @property
    def _llm_type(self) -> str:
        return "summary-fake"

    def _generate(self, messages, *args, **kwargs) -> ChatResult:
        raise NotImplementedError("摘要器只走异步路径")

    async def _agenerate(self, messages, *args, **kwargs) -> ChatResult:
        self.seen = self.seen + [list(messages)]
        if self.fail_with:
            raise RuntimeError(self.fail_with)
        if self.gate is not None:
            await self.gate.wait()
        if self.sleep_seconds:
            await asyncio.sleep(self.sleep_seconds)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])


def _settings(**over):
    kw = {
        "_env_file": None,  # 屏蔽 .env:保证单测封闭,同 tests/test_config.py 口径
        "llm_base_url": "https://api.deepseek.com",
        "llm_api_key": "sk-test",
        "llm_model": "deepseek-chat",
        "llm_temperature": 0.0,  # 钉死:_env_file=None 不挡 os.environ,环境变量会盖掉字段默认值
    }
    kw.update(over)
    return Settings(**kw)


def _store_with(cid: str) -> InMemoryContextStore:
    store = InMemoryContextStore()
    store.seed(cid, [
        ContextRow(1, "user", "订单 1001 的耳机什么时候发货"),
        ContextRow(2, "assistant", "已由顺丰发出,预计三天到"),
    ])
    return store


def _kick(s: Summarizer, cid: str, old_summary: str = "") -> bool:
    return s.kick_off(cid, BATCH, 1, 2, old_summary, est_tokens=2000, layer2_budget=1695)


# ── 提示词契约(spec §5(评估校准版)逐字 + 组装形态)──────────────────

def test_system_prompt_verbatim():
    """SUMMARY_SYSTEM_PROMPT 与现行契约逐字一致(评估集验证的对象);
    Task 15 按评估结果仅澄清规则 2/4 措辞(四条规则原样保留),此处随之留痕。"""
    assert SUMMARY_SYSTEM_PROMPT == (
        "你是电商客服的对话摘要器。把【待压缩对话】压缩成一段梗概,供客服后续轮次了解早期对话。\n"
        "\n"
        "规则:\n"
        "1. 只提炼事实与诉求:问过哪款商品、报过的订单号/手机号等关键要素、明确诉求、还没解决的问题\n"
        "2. 对话里没出现的内容一个字不许编;寒暄闲聊一概不留,不要对对话内容作评价或说明\n"
        "3. 旧梗概只是背景,输出不得复述、合并或改写它们,只覆盖新批次\n"
        "4. 长度几十到两百字,一段成文;整批没有可提炼的事实时只输出「无」"
    )


async def test_prompt_contract():
    """输入 = [System(§5), Human(旧梗概背景段 + 批次文本)];空旧梗概则背景段整段缺席。"""
    store = _store_with("c1")
    fake = SummaryFakeLLM()
    s = Summarizer(fake, store, _settings())
    old = "旧梗概:用户报过手机号 13800000001"
    assert _kick(s, "c1", old_summary=old) is True
    await s.wait_done()

    assert len(fake.seen) == 1  # 一次外呼
    system, human = fake.seen[0]
    assert isinstance(system, SystemMessage) and system.content == SUMMARY_SYSTEM_PROMPT
    assert "没出现的内容一个字不许编" in system.content
    assert isinstance(human, HumanMessage)
    assert "【旧梗概(背景,勿复述)】" in human.content
    assert old in human.content
    assert "【待压缩对话】" in human.content and BATCH in human.content
    # 次序:背景段在前,批次在后
    assert human.content.index("【旧梗概(背景,勿复述)】") < human.content.index("【待压缩对话】")

    # 空旧梗概:背景段不出现,Human 直接以批次开头
    fake2 = SummaryFakeLLM()
    s2 = Summarizer(fake2, store, _settings())
    assert _kick(s2, "c1") is True
    await s2.wait_done()
    human2 = fake2.seen[0][1]
    assert "旧梗概" not in human2.content
    assert human2.content == "【待压缩对话】\n" + BATCH


# ── 正常路径:落表推进 + done 留痕 ───────────────────────────────────

async def test_kick_off_runs_task_and_advances_store(caplog):
    """kick_off True → 任务压完落表(seq=1)、投影与 summary_upto 推进、done 留痕带段号与边界。"""
    store = _store_with("c1")
    fake = SummaryFakeLLM()
    s = Summarizer(fake, store, _settings())
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        assert _kick(s, "c1") is True
        await s.wait_done()

    snap = await store.load_context("c1")
    assert snap.summary_upto == 2          # 锚点推进到 upto
    assert snap.summary == fake.reply      # 投影 = 唯一段全文(strip 后)
    assert len(store._segments["c1"]) == 1 and store._segments["c1"][0] == (1, 2, fake.reply)
    assert any("summary done 第1段 覆盖(1..2)" in r.getMessage() for r in caplog.records)
    assert any("summary start 覆盖(1..2)" in r.getMessage() for r in caplog.records)


async def test_summary_text_is_stripped():
    """模型输出首尾空白 strip 后才入表(输出不加任何前后缀,落表干净)。"""
    store = _store_with("c1")
    fake = SummaryFakeLLM(reply="  梗概正文  \n")
    s = Summarizer(fake, store, _settings())
    assert _kick(s, "c1") is True
    await s.wait_done()
    snap = await store.load_context("c1")
    assert snap.summary == "梗概正文"


# ── 单飞守卫(RR3)──────────────────────────────────────────────────

async def test_skip_when_inflight(caplog):
    """首任务在途时二次 kick_off → False + skip 留痕;守卫不重复起任务,首任务完成只落一段。"""
    store = _store_with("c1")
    gate = asyncio.Event()
    fake = SummaryFakeLLM(gate=gate)
    s = Summarizer(fake, store, _settings())
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        assert _kick(s, "c1") is True
        assert _kick(s, "c1") is False          # 首任务还挂在 gate 上,守卫占用中
        gate.set()
        await s.wait_done()
        assert len(fake.seen) == 1              # 两次 kick_off 只发起了一次外呼(第二次真 skip)

    assert any("summary skip 会话已在摘要中" in r.getMessage() for r in caplog.records)
    assert len(store._segments["c1"]) == 1      # store 只有一段
    snap = await store.load_context("c1")
    assert snap.summary == fake.reply and snap.summary_upto == 2


def test_create_task_failure_releases_guard(monkeypatch, caplog):
    """终审 Minor:asyncio.create_task 起不来(无运行中的事件循环)时,守卫必须回滚并
    返回 False——占着不放会让该会话层 2 永久超预算且每轮 skip,调用方本轮也不该被拖累。"""
    import app.services.summarizer as summarizer_mod

    def boom(coro):
        coro.close()      # 关掉未消费的协程,别留 never-awaited 警告
        raise RuntimeError("no running event loop")

    monkeypatch.setattr(summarizer_mod.asyncio, "create_task", boom)
    store = _store_with("c1")
    s = Summarizer(SummaryFakeLLM(), store, _settings())
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert _kick(s, "c1") is False
        assert s._inflight == set()                    # 守卫已回滚,后续轮可重触发
        assert any(r.getMessage().startswith("summary fail:") for r in caplog.records)


# ── 失败路径:留痕 + 守卫释放(自愈)────────────────────────────────

async def test_fail_logs_and_releases(caplog):
    """外呼抛异常 → `summary fail: {err}`(warning + exc_info),守卫释放,后续 kick_off 能再来。"""
    store = _store_with("c1")
    fake = SummaryFakeLLM(fail_with="upstream down")
    s = Summarizer(fake, store, _settings())
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert _kick(s, "c1") is True
        await s.wait_done()

        fails = [r for r in caplog.records
                 if "summary fail: upstream down" in r.getMessage()]
        assert fails and fails[0].levelno == logging.WARNING and fails[0].exc_info is not None
        assert not any("summary done" in r.getMessage() for r in caplog.records)

        # 守卫已释放:换回健康 fake 同会话再触发,能完整跑完
        fake.fail_with = ""
        assert _kick(s, "c1") is True
        await s.wait_done()
    assert len(store._segments["c1"]) == 1


async def test_timeout_counts_as_fail(caplog):
    """外呼超过 settings.summary_timeout_seconds → wait_for 到点走同款 fail 路径,守卫释放。"""
    store = _store_with("c1")
    settings = _settings(summary_timeout_seconds=0.01)  # 只需远小于 fake 的挂起时长(99s)
    fake = SummaryFakeLLM(sleep_seconds=99)
    s = Summarizer(fake, store, settings)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert _kick(s, "c1") is True
        await s.wait_done()

        fails = [r for r in caplog.records if r.getMessage().startswith("summary fail:")]
        assert fails and fails[0].exc_info is not None
        assert not any("summary done" in r.getMessage() for r in caplog.records)
        assert len(store._segments["c1"]) == 0

        # 守卫已释放(锚点未动,下次触发重来);放宽超时让重试能跑完
        # (langchain ainvoke 首调冷启 >10ms,0.01s 只用于触发挂起路径,不用于重试)
        fake.sleep_seconds = 0.0
        settings.summary_timeout_seconds = 1.0
        assert _kick(s, "c1") is True
        await s.wait_done()
    assert len(store._segments["c1"]) == 1
