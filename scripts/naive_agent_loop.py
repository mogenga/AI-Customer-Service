# scripts/naive_agent_loop.py
"""祛魅热身:不用任何 agent 框架,手写一个最裸的 Agent 循环。

Agent 的本质就是一个 while 循环,只有三步:
    1. 把全部消息(含之前的工具结果)POST 给 LLM;
    2. 回包带 tool_calls → 按名字执行工具,把结果以 {"role": "tool", ...} 回灌,continue 下一轮;
    3. 回包不带 tool_calls → 打印最终回答,break 收敛。

所谓「框架」(LangGraph / create_agent / ...)做的不过是这件事——本脚本一点不加遮掩:
tools 字段就是手写的 JSON schema dict 列表,即模型真实「看到」的东西的原始线格式。

用法:
    uv run python scripts/naive_agent_loop.py "订单 1001 到哪了" [--max-steps 8]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx

# 脚本在 scripts/ 下直接运行时 sys.path[0] 是 scripts/,手动把仓库根加进来才能 import app.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings  # noqa: E402
from app.tools.ecommerce import query_logistics, query_order, query_product  # noqa: E402

# ── 工具的「原始线格式」:手写 JSON schema,模型看到的就是这些 dict ──
# 这里故意不调用 langchain 的 convert_to_openai_tool(),手敲一遍才看得见线格式长什么样。
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "query_order",
            "description": "查询订单信息(状态、金额、商品明细)。用户询问订单状态或明细时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号,如 1001"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_product",
            "description": "查询商品信息(标题、价格、库存、标签)。用户询问商品详情时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "string", "description": "商品编号,如 P001"},
                },
                "required": ["product_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_logistics",
            "description": "查询订单物流进度(承运商、运单号、轨迹事件)。用户询问「到哪了/什么时候到」时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号,如 1001"},
                },
                "required": ["order_id"],
            },
        },
    },
]

# 工具名 → 实现。langchain @tool 对象在这里只当普通 async 函数用(.ainvoke(args_dict))。
TOOL_IMPL = {
    "query_order": query_order,
    "query_product": query_product,
    "query_logistics": query_logistics,
}

SYSTEM_PROMPT = "你是电商客服,用中文回答。需要订单/商品/物流数据时必须调用查询工具获取,不要编造。"
SEPARATOR = "─" * 60


async def call_llm(client: httpx.AsyncClient, messages: list) -> dict:
    """POST /chat/completions,返回回包里的 choice.message(原始 dict)。"""
    settings = get_settings()
    resp = await client.post(
        f"{settings.llm_base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        json={
            "model": settings.llm_model,
            "messages": messages,
            "tools": TOOLS_SCHEMA,
        },
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]


async def execute_tool(name: str, raw_arguments: str) -> str:
    """按名字分发执行工具,返回要回灌给模型的字符串(出错也回灌,让模型知情而非崩掉循环)。"""
    try:
        args = json.loads(raw_arguments) if raw_arguments.strip() else {}
    except json.JSONDecodeError as exc:
        return json.dumps({"error": f"参数不是合法 JSON: {exc}"}, ensure_ascii=False)

    if name not in TOOL_IMPL:
        return json.dumps({"error": f"未知工具 {name},可用: {list(TOOL_IMPL)}"}, ensure_ascii=False)
    try:
        return await TOOL_IMPL[name].ainvoke(args)
    except Exception as exc:  # noqa: BLE001 —— 工具侧任何失败都以 error JSON 回灌
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)


async def run(question: str, max_steps: int) -> None:
    settings = get_settings()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    print(f"用户:{question}")

    step = 0
    async with httpx.AsyncClient(timeout=60.0) as client:
        while True:
            step += 1
            if step > max_steps:
                print(f"\n[已达步数上限] {max_steps} 轮内未收敛(模型可能一直要求调工具),退出。")
                sys.exit(1)

            print(f"\n{SEPARATOR}\n第 {step} 轮:POST {len(messages)} 条消息给 LLM")
            message = await call_llm(client, messages)
            tool_calls = message.get("tool_calls")

            if not tool_calls:  # 模型不再要工具 → 这就是最终回答,收敛退出
                print(f"{SEPARATOR}\n助手:{message.get('content') or '(空回答)'}")
                return

            # 先把模型「想调工具」这条 assistant 消息原样入列,后面的 tool 结果才有 tool_call_id 可挂
            messages.append({
                "role": "assistant",
                "content": message.get("content"),
                "tool_calls": tool_calls,
            })
            for call in tool_calls:
                name = call["function"]["name"]
                raw_arguments = call["function"]["arguments"]
                print(f"→ 调用 {name}({raw_arguments})")
                result = await execute_tool(name, raw_arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": result,
                })
            continue  # 工具结果已回灌,进入下一轮把结果交给模型


def main() -> None:
    parser = argparse.ArgumentParser(
        description="裸 Agent 循环演示:调 LLM → 有 tool_calls 就执行工具回灌 → 没有就收敛,不用任何 agent 框架。",
    )
    parser.add_argument("question", help='用户问题,如 "订单 1001 到哪了"')
    parser.add_argument("--max-steps", type=int, default=8, help="最大循环轮数(防跑飞),缺省 8")
    args = parser.parse_args()
    asyncio.run(run(args.question, args.max_steps))


if __name__ == "__main__":
    main()
