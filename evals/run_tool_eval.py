# evals/run_tool_eval.py
"""ch02 工具链标注问法评估:3 条用例跑真实模型链路(非 TDD,数据类产出的验证方式)。

前置:.env 指向真模型;docker compose up -d(数据已灌)。
跑:env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY uv run python evals/run_tool_eval.py
退出码:全过 0,有败 1。
"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 直接跑脚本时把仓库根加入 import 路径

from langchain_core.messages import ToolMessage

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.db.engine import create_db_engine, create_session_factory
from app.services.chat_service import ChatService
from app.services.session_store_mysql import MysqlSessionStore
from app.tools import build_tools

CASES = [
    {"q": "订单 1001 的物流到哪了", "expect_tool": "query_logistics"},
    {"q": "退货政策是什么", "expect_tool": "query_faq", "expect_faq_rows_min": 1},
    # ch03 翻正:向量检索后「邮费」换说法也能召回(ch02 时此处 0 行漏召回)
    # 前置:build_knowledge 已跑完;知识库为空时本 case 必然翻红(query_faq 不再读 faq 表)
    {"q": "邮费是多少", "expect_tool": "query_faq", "expect_faq_rows_min": 1},
]


async def run_case(settings, case) -> tuple[bool, str]:
    engine = create_db_engine(settings)
    sf = create_session_factory(engine)
    store = MysqlSessionStore(sf)
    service = ChatService(
        store=store, llm=get_chat_model(settings), token_budget=settings.history_token_budget,
        # ChatService 以 (conversation_id, 用户原话) 两位置参调用(G4);本评估不落池,原话丢弃
        tools_builder=lambda cid, user_message=None: build_tools(sf, cid),
        tool_timeout_seconds=settings.tool_timeout_seconds,
        tool_max_retries=settings.tool_max_retries,
        tool_retry_delay_seconds=settings.tool_retry_delay_seconds,
        # query_faq v2 现含改写 LLM+embed+hybrid+rerank 多外呼,5s 撑不住(与 main 装配同款);
        # low_conf_sink 不接:评估问法不落低置信度池(污染数据)
        tool_timeouts={"query_faq": settings.faq_tool_timeout_seconds},
    )
    cid = await store.get_or_create(None, "eval-guest")
    tools_called, reply = [], []
    async for ev in service.stream_reply(cid, case["q"]):
        if ev["type"] == "tool" and ev["status"] == "running":
            tools_called.append(ev["name"])
        elif ev["type"] == "delta":
            reply.append(ev["content"])
    history = await store.get_history(cid)
    faq_rows = None
    for m in history:
        if isinstance(m, ToolMessage) and m.content.lstrip().startswith("{"):
            data = json.loads(m.content)
            if isinstance(data, dict) and "results" in data:
                faq_rows = len(data["results"])
    await engine.dispose()

    ok, why = True, []
    if case["expect_tool"] not in tools_called:
        ok = False
        why.append(f"工具选择不符: 期望 {case['expect_tool']}, 实际 {tools_called}")
    if "expect_faq_rows" in case and faq_rows != case["expect_faq_rows"]:
        ok = False
        why.append(f"faq 行数不符: 期望 {case['expect_faq_rows']}, 实际 {faq_rows}")
    if "expect_faq_rows_min" in case and (faq_rows is None or faq_rows < case["expect_faq_rows_min"]):
        ok = False
        why.append(f"faq 行数不足: 期望 ≥{case['expect_faq_rows_min']}, 实际 {faq_rows}")
    if not "".join(reply).strip():
        ok = False
        why.append("最终回答为空")
    return ok, "; ".join(why) or "PASS"


async def main() -> int:
    settings = get_settings()
    all_ok = True
    for case in CASES:
        ok, msg = await run_case(settings, case)
        all_ok &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] {case['q']} -> {msg}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
