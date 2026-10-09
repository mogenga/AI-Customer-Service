# evals/run_tool_eval.py
"""ch02 工具链标注问法评估(ch05 起跑 LangGraph 图编排):3 条用例跑真实模型链路(非 TDD,数据类产出的验证方式)。

前置:.env 指向真模型;docker compose up -d(数据已灌)。
跑:env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY uv run python evals/run_tool_eval.py
退出码:全过 0,有败 1。

ch05 编排语义变化:query_faq 不再是 Agent 的工具调用——知识路由检索节点程序化
预取证据,调用凭证是 sources 事件(旧实现扫历史 ToolMessage 的出参 JSON);业务
三件套仍走 Agent 工具环,tool 状态帧判据不变。
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 直接跑脚本时把仓库根加入 import 路径

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.db.engine import create_db_engine, create_session_factory
from app.graph.builder import build_graph
from app.services.graph_service import GraphChatService
from app.services.session_store_mysql import MysqlSessionStore
from app.tools import make_toolkit_builder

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
    graph = build_graph(llm=get_chat_model(settings), settings=settings, store=store)
    service = GraphChatService(
        graph, store, settings,
        # 评估问法不落低置信度池(污染数据),sink 传 None(检索闸/自评闸都不落)
        make_toolkit_builder(sf, settings, None))
    cid = await store.get_or_create(None, "eval-guest")
    tools_called, reply, faq_rows = [], [], None
    async for ev in service.stream_reply(cid, case["q"]):
        if ev["type"] == "tool" and ev["status"] == "running":
            tools_called.append(ev["name"])
        elif ev["type"] == "sources":
            tools_called.append("query_faq")   # 检索节点程序化调用无 tool 帧,sources 即调用凭证
            faq_rows = len(ev["items"])
        elif ev["type"] == "delta":
            reply.append(ev["content"])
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
