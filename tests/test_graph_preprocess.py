# tests/test_graph_preprocess.py
"""预处理节点单测:resolve_ctx 透传与 LLM 指代消解、classify_intent 八类 + confidence +
小模型低置信升级 + 「其他」兜底、route_by_intent 路由表,以及两节点 prompt 组装
(历史窗口/角色渲染/本轮消息只出现一次)。

ch07 起历史改吃组装产物:prompt 滑窗只切 model_history(assemble_ctx 产),messages
键不再进 prompt;ctx_summary 非空时「早期对话梗概」段置顶(不占滑窗额度);两种
resolve 形态(透传/LLM)每轮各打一行 [ctx:history_ctx](log == prompt 历史段原文),
classify_intent 不打(resolve 每轮必跑,闲聊/投诉/兜底轮也有观测根)。

fake LLM 用 RunnableLambda 返回固定文本(先例:make_query_faq 集成测试的 rewriter 注入形态)
——这里钉死的是解析/兜底/升级/路由/prompt 语义,不掺真 LLM 的随机性;真模型接线由装配任务验。
"""
import asyncio
import logging
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from app.graph.nodes.preprocess import (
    make_classify_intent,
    make_resolve_ctx,
    resolve_ctx,
    route_by_intent,
)
from app.graph.prompts import INTENT_SYSTEM_PROMPT, RESOLVE_SYSTEM_PROMPT


def _capture(reply: str):
    """fake LLM:记录每次收到的完整 prompt(消息列表),固定返回 reply。"""
    prompts: list = []

    def _fake(messages):
        prompts.append(messages)
        return reply

    return RunnableLambda(_fake), prompts


async def test_resolve_ctx_passes_through_user_message():
    # 缺省透传形态(无 LLM):resolved_question 原样取 user_message,本轮消息进 turn_messages
    out = await resolve_ctx({"user_message": "这个多少钱", "model_history": []}, {"configurable": {}})
    assert out == {
        "resolved_question": "这个多少钱",
        "turn_messages": [HumanMessage("这个多少钱")],
    }


async def test_resolve_ctx_uses_llm_rewrite():
    fake = RunnableLambda(lambda _: '{"resolved_question": "订单 1001 的耳机能退吗"}')
    out = await make_resolve_ctx(fake, timeout=1.0)(
        {"user_message": "它能退吗", "model_history": [HumanMessage("订单 1001 买的耳机")]},
        {"configurable": {}})
    assert out["resolved_question"] == "订单 1001 的耳机能退吗"
    assert out["turn_messages"] == [HumanMessage("它能退吗")]


async def test_resolve_ctx_passthrough_when_complete():
    fake = RunnableLambda(lambda _: '{"resolved_question": "退货政策是什么"}')
    out = await make_resolve_ctx(fake, timeout=1.0)(
        {"user_message": "退货政策是什么", "model_history": []}, {"configurable": {}})
    assert out["resolved_question"] == "退货政策是什么"


async def test_resolve_ctx_falls_back_on_garbage_and_error():
    for fake in (RunnableLambda(lambda _: "没有 JSON"), RunnableLambda(lambda _: '{"resolved_question": ""}')):
        out = await make_resolve_ctx(fake, timeout=1.0)(
            {"user_message": "它能退吗", "model_history": []}, {"configurable": {}})
        assert out["resolved_question"] == "它能退吗"
    async def boom(_): raise RuntimeError("down")
    out = await make_resolve_ctx(RunnableLambda(boom), timeout=1.0)(
        {"user_message": "它能退吗", "model_history": []}, {"configurable": {}})
    assert out["resolved_question"] == "它能退吗"


async def test_resolve_ctx_times_out_fast():
    async def slow(_):
        await asyncio.sleep(0.5)
        return '{"resolved_question": "x"}'
    started = time.monotonic()
    out = await make_resolve_ctx(RunnableLambda(slow), timeout=0.05)(
        {"user_message": "原话", "model_history": []}, {"configurable": {}})
    assert out["resolved_question"] == "原话"
    assert time.monotonic() - started < 0.3


async def test_resolve_prompt_keeps_current_message_once():
    """组装产物 model_history 的尾部就是本轮 HumanMessage;prompt 里同一句话只能出现一次。"""
    fake, prompts = _capture('{"resolved_question": "订单 1001 的耳机能退吗"}')
    state = {
        "user_message": "它能退吗",
        "model_history": [
            HumanMessage("订单 1001 买的耳机"),
            AIMessage("好的,请稍等"),
            HumanMessage("它能退吗"),          # 本轮原话就在 model_history 尾部
        ],
    }
    out = await make_resolve_ctx(fake, timeout=1.0)(state, {"configurable": {}})
    assert out["resolved_question"] == "订单 1001 的耳机能退吗"
    prompt = prompts[0][-1].content
    assert prompt.count("它能退吗") == 1
    assert "订单 1001 买的耳机" in prompt


async def test_resolve_prompt_window_roles_and_empty_history():
    """resolve prompt 形状:系统提示 + 最近 6 条历史(角色: 内容)+ 本轮原话;
    历史为空时省略历史段。"""
    fake, prompts = _capture('{"resolved_question": "x"}')
    node = make_resolve_ctx(fake, timeout=1.0)
    history = [HumanMessage(f"用户话{i}") if i % 2 == 0 else AIMessage(f"客服话{i}") for i in range(8)]
    await node({"user_message": "本轮问题", "model_history": [*history, HumanMessage("本轮问题")]},
               {"configurable": {}})
    prompt = prompts[0][-1].content
    assert prompts[0][0].content == RESOLVE_SYSTEM_PROMPT
    assert "最近对话:" in prompt
    # 窗口 6:本轮消息先剔除,再取最近 6 条历史(= 历史下标 2..7)
    assert "用户话0" not in prompt and "客服话1" not in prompt
    assert "用户: 用户话2" in prompt and "客服: 客服话3" in prompt
    assert "客服话7" in prompt
    assert prompt.endswith("用户本轮消息:本轮问题")

    await node({"user_message": "单独问题", "model_history": []}, {"configurable": {}})
    prompt = prompts[1][-1].content
    assert "最近对话:" not in prompt
    assert prompt == "用户本轮消息:单独问题"


async def test_classify_eight_classes_and_confidence():
    fake = RunnableLambda(lambda _: '{"intent": "售后", "confidence": 0.82}')
    out = await make_classify_intent(fake, timeout=1.0)({"user_message": "耳机坏了", "model_history": []})
    assert out == {"intent": "售后", "route": "after_sales", "intent_confidence": 0.82}


async def test_classify_weird_question_goes_other():
    fake = RunnableLambda(lambda _: '{"intent": "其他", "confidence": 0.9}')
    out = await make_classify_intent(fake, timeout=1.0)({"user_message": "帮我写首诗", "model_history": []})
    assert out["intent"] == "其他" and out["route"] == "knowledge"


async def test_classify_parses_intent_and_confidence():
    # 多余键(reason)不影响解析;三个返回键逐键全等
    fake = RunnableLambda(lambda _: '{"intent": "投诉", "reason": "用户不满", "confidence": 0.77}')
    node = make_classify_intent(fake)
    out = await node({"user_message": "我要投诉", "model_history": []})
    assert out == {"intent": "投诉", "route": "complaint", "intent_confidence": 0.77}


async def test_classify_falls_back_to_other_on_garbage():
    for fake in (RunnableLambda(lambda _: "不是 JSON"), RunnableLambda(lambda _: '{"intent": "外星"}'),
                 RunnableLambda(lambda _: '{"intent": "闲聊"}'),
                 RunnableLambda(lambda _: '{"intent": ["物流"], "confidence": 0.9}')):
        out = await make_classify_intent(fake, timeout=1.0)({"user_message": "x", "model_history": []})
        assert out == {"intent": "其他", "route": "knowledge", "intent_confidence": 0.0}
    # 第三例:缺 confidence 键 → 其他(强制 JSON 契约);第四例:非字符串 intent 不抛栈


async def test_classify_falls_back_on_llm_error():
    async def boom(_): raise RuntimeError("upstream down")
    out = await make_classify_intent(RunnableLambda(boom), timeout=1.0)({"user_message": "查订单", "model_history": []})
    assert out == {"intent": "其他", "route": "knowledge", "intent_confidence": 0.0}


async def test_classify_times_out_to_other():
    async def slow(_):
        await asyncio.sleep(0.5)
        return '{"intent": "物流", "confidence": 0.9}'
    started = time.monotonic()
    out = await make_classify_intent(RunnableLambda(slow), timeout=0.05)({"user_message": "到哪了", "model_history": []})
    assert out == {"intent": "其他", "route": "knowledge", "intent_confidence": 0.0}
    assert time.monotonic() - started < 0.3


@pytest.mark.parametrize("reply", [
    '{"intent": "物流", "confidence": "0.9"}',    # 字符串数字
    '{"intent": "物流", "confidence": 1.5}',      # 超上界
    '{"intent": "物流", "confidence": -0.1}',     # 超下界
    '{"intent": "物流", "confidence": null}',     # 空值
    '{"intent": "物流", "confidence": true}',     # bool 不是合法数值
])
async def test_classify_rejects_invalid_confidence(reply):
    out = await make_classify_intent(RunnableLambda(lambda _: reply), timeout=1.0)(
        {"user_message": "到哪了", "model_history": []})
    assert out == {"intent": "其他", "route": "knowledge", "intent_confidence": 0.0}


async def test_classify_normalizes_integer_confidence():
    out = await make_classify_intent(RunnableLambda(lambda _: '{"intent": "物流", "confidence": 1}'),
                                     timeout=1.0)({"user_message": "到哪了", "model_history": []})
    assert out["intent_confidence"] == 1.0
    assert isinstance(out["intent_confidence"], float)


async def test_classify_escalates_when_small_confident_low():
    small = RunnableLambda(lambda _: '{"intent": "商品咨询", "confidence": 0.3}')
    big = RunnableLambda(lambda _: '{"intent": "售后", "confidence": 0.9}')
    out = await make_classify_intent(big, small_llm=small, escalation_threshold=0.6, timeout=1.0)(
        {"user_message": "耳机坏了", "model_history": []})
    assert out == {"intent": "售后", "route": "after_sales", "intent_confidence": 0.9}


async def test_classify_uses_small_when_confident():
    small = RunnableLambda(lambda _: '{"intent": "物流", "confidence": 0.9}')
    async def boom(_): raise AssertionError("大模型不应被调")
    out = await make_classify_intent(RunnableLambda(boom), small_llm=small, escalation_threshold=0.6, timeout=1.0)(
        {"user_message": "到哪了", "model_history": []})
    assert out["intent"] == "物流" and out["intent_confidence"] == 0.9


async def test_classify_small_at_threshold_is_used():
    # 边界:confidence == threshold 采用小模型(>= 语义),大模型不得被调
    small = RunnableLambda(lambda _: '{"intent": "物流", "confidence": 0.6}')
    async def boom(_): raise AssertionError("大模型不应被调")
    out = await make_classify_intent(RunnableLambda(boom), small_llm=small,
                                     escalation_threshold=0.6, timeout=1.0)(
        {"user_message": "到哪了", "model_history": []})
    assert out["intent"] == "物流"


async def test_classify_small_error_escalates():
    async def small_boom(_): raise RuntimeError("small down")
    big = RunnableLambda(lambda _: '{"intent": "订单", "confidence": 0.8}')
    out = await make_classify_intent(big, small_llm=RunnableLambda(small_boom), timeout=1.0)(
        {"user_message": "订单 1001", "model_history": []})
    assert out["intent"] == "订单"


async def test_classify_small_garbage_or_missing_confidence_escalates():
    for small_reply in ("小模型胡说", '{"intent": "商品咨询"}'):
        small = RunnableLambda(lambda _, r=small_reply: r)
        big = RunnableLambda(lambda _: '{"intent": "退款退货", "confidence": 0.7}')
        out = await make_classify_intent(big, small_llm=small, timeout=1.0)(
            {"user_message": "我要退", "model_history": []})
        assert out["intent"] == "退款退货" and out["intent_confidence"] == 0.7


async def test_classify_small_timeout_escalates():
    async def small_slow(_):
        await asyncio.sleep(0.5)
        return '{"intent": "物流", "confidence": 0.99}'
    big = RunnableLambda(lambda _: '{"intent": "订单", "confidence": 0.8}')
    started = time.monotonic()
    out = await make_classify_intent(big, small_llm=RunnableLambda(small_slow), timeout=0.05)(
        {"user_message": "订单 1001", "model_history": []})
    assert out["intent"] == "订单"
    assert time.monotonic() - started < 0.3


async def test_classify_big_failure_after_escalation_falls_back_to_other():
    small = RunnableLambda(lambda _: '{"intent": "商品咨询", "confidence": 0.2}')
    async def boom(_): raise RuntimeError("big down")
    out = await make_classify_intent(RunnableLambda(boom), small_llm=small, timeout=1.0)(
        {"user_message": "x", "model_history": []})
    assert out == {"intent": "其他", "route": "knowledge", "intent_confidence": 0.0}


async def test_classify_prompt_keeps_current_message_once_and_window():
    fake, prompts = _capture('{"intent": "售后", "confidence": 0.9}')
    history = [HumanMessage(f"历史问{i}") if i % 2 == 0 else AIMessage(f"历史答{i}") for i in range(5)]
    state = {"user_message": "耳机坏了", "model_history": [*history, HumanMessage("耳机坏了")]}
    await make_classify_intent(fake, timeout=1.0)(state)
    prompt = prompts[0][-1].content
    assert prompts[0][0].content == INTENT_SYSTEM_PROMPT
    assert prompt.count("耳机坏了") == 1        # 种子消息不与「用户本轮消息」重复
    assert "历史问0" not in prompt               # 窗口 4:最早的被裁掉
    assert "历史答1" in prompt and "历史答3" in prompt
    assert "最近对话:" in prompt


async def test_classify_log_contract(caplog):
    caplog.set_level(logging.INFO, logger="app.graph.nodes.preprocess")
    small = RunnableLambda(lambda _: '{"intent": "商品咨询", "confidence": 0.3}')
    big = RunnableLambda(lambda _: '{"intent": "售后", "confidence": 0.9}')
    await make_classify_intent(big, small_llm=small, escalation_threshold=0.6, timeout=1.0)(
        {"user_message": "耳机坏了", "model_history": []})
    line = next(r.message for r in caplog.records
                if r.message.startswith("[node:classify_intent] intent="))
    assert "intent=售后" in line and "confidence=0.9" in line
    assert "route=after_sales" in line and "escalated=True" in line

    caplog.clear()
    await make_classify_intent(big, timeout=1.0)({"user_message": "耳机坏了", "model_history": []})
    line = next(r.message for r in caplog.records
                if r.message.startswith("[node:classify_intent] intent="))
    assert "escalated=False" in line


# ── ch07:预处理吃组装产物(滑窗只切 model_history / 梗概置顶不占窗 / history_ctx 每轮必打)──

async def test_history_ctx_logged_with_summary(caplog):
    """D10:LLM 形态 resolve 每轮打一行 [ctx:history_ctx]——摘要行 + 滑窗逐条,
    行文本 = _build_prompt_input 渲染进 prompt 的历史段原文(log == prompt);
    本轮原话已从滑窗剔除,不出现在 history_ctx 里。"""
    caplog.set_level(logging.INFO, logger="app.graph.nodes.preprocess")
    fake, prompts = _capture('{"resolved_question": "订单 1001 的耳机能退吗"}')
    state = {
        "user_message": "它能退吗",
        "ctx_summary": "用户问过订单1001退款",
        "model_history": [
            HumanMessage("订单 1001 买的耳机"),
            AIMessage("好的,请稍等"),
            HumanMessage("它能退吗"),          # 本轮原话在尾部:渲染滑窗前先剔除
        ],
    }
    await make_resolve_ctx(fake, timeout=1.0)(state, {"configurable": {"thread_id": "t-hist"}})
    body = next(r.message for r in caplog.records if r.message.startswith("[ctx:history_ctx]"))
    assert "thread=t-hist" in body
    assert "summary=用户问过订单1001退款" in body
    assert "#0 用户: 订单 1001 买的耳机" in body
    assert "#1 客服: 好的,请稍等" in body
    assert "它能退吗" not in body              # 尾部本轮原话不进滑窗行
    # log == prompt:同一批行就是 prompt 历史段原文
    prompt = prompts[0][-1].content
    assert "用户: 订单 1001 买的耳机" in prompt and "客服: 好的,请稍等" in prompt


async def test_history_ctx_logged_on_plain_resolve(caplog):
    """透传形态(无 LLM)也每轮打 history_ctx——闲聊/投诉/兜底轮的可观测根;
    无梗概时摘要位记 -。"""
    caplog.set_level(logging.INFO, logger="app.graph.nodes.preprocess")
    await resolve_ctx({"user_message": "你好呀", "ctx_summary": "",
                       "model_history": [HumanMessage("在吗"), AIMessage("在的,请讲")]},
                      {"configurable": {"thread_id": "t-plain"}})
    body = next(r.message for r in caplog.records if r.message.startswith("[ctx:history_ctx]"))
    assert "thread=t-plain" in body
    assert "summary=-" in body
    assert "#0 用户: 在吗" in body
    assert "#1 客服: 在的,请讲" in body


async def test_summary_prepended_before_window():
    """ctx_summary 非空 → 「早期对话梗概」段置顶在最近对话之前(不占滑窗额度);
    为空串 → 整段缺席。"""
    fake, prompts = _capture('{"resolved_question": "x"}')
    state = {
        "user_message": "那现在呢",
        "ctx_summary": "用户问过订单1001退款",
        "model_history": [HumanMessage("订单 1001 买的耳机"), AIMessage("已登记")],
    }
    await make_resolve_ctx(fake, timeout=1.0)(state, {"configurable": {}})
    prompt = prompts[0][-1].content
    assert prompt.startswith("早期对话梗概:\n用户问过订单1001退款")
    assert prompt.index("早期对话梗概:") < prompt.index("最近对话:")

    prompts.clear()
    await make_resolve_ctx(fake, timeout=1.0)(
        {"user_message": "那现在呢", "ctx_summary": "",
         "model_history": [HumanMessage("订单 1001 买的耳机")]}, {"configurable": {}})
    prompt = prompts[0][-1].content
    assert "早期对话梗概" not in prompt
    assert prompt.startswith("最近对话:")


async def test_window_slices_model_history_not_messages():
    """历史只认组装产物:model_history 进 prompt,messages 键被完全无视(退役通道)。"""
    fake, prompts = _capture('{"resolved_question": "x"}')
    state = {
        "user_message": "它能退吗",
        "messages": [HumanMessage("只在messages里的旧历史")],
        "model_history": [HumanMessage("只在model_history里的新历史"), HumanMessage("它能退吗")],
    }
    await make_resolve_ctx(fake, timeout=1.0)(state, {"configurable": {}})
    prompt = prompts[0][-1].content
    assert "只在messages里的旧历史" not in prompt
    assert "只在model_history里的新历史" in prompt


def test_route_by_intent_maps_to_nodes():
    assert route_by_intent({"route": "knowledge"}) == "retrieve_knowledge"
    assert route_by_intent({"route": "business"}) == "agent"
    assert route_by_intent({"route": "complaint"}) == "complaint_reply"
    assert route_by_intent({"route": "chitchat"}) == "chitchat_reply"
    assert route_by_intent({}) == "retrieve_knowledge"      # 缺路由兜底知识路
