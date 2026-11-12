# scripts/langfuse_intent_cost.py
"""按意图把 token 花销分堆(验收 5 的命令行取证入口,ch09 T13)。

数据源 = Langfuse Metrics API(意图在 classify_intent 打成 `intent:<分类>` tag,
见 app/core/observability.py)。查询口径与接口共用 `app.services.intent_cost`:
tags 明细拿归属、traceId 汇总拿 token/cost,再客户端聚合——真机 4.78 上 tags 只落在
零成本 intent-tagged 事件行,单查询加总会得到「每意图 0 token」的假账。

用法: uv run python scripts/langfuse_intent_cost.py --days 1
退出码: 0 = 查询成功(哪怕窗口内零行);1 = Langfuse 未配置或查询失败。
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

# 脚本在 scripts/ 下直接运行时 sys.path[0] 是 scripts/,手动把仓库根加进来才能 import app.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings  # noqa: E402
from app.core.observability import build_langfuse, langfuse_enabled  # noqa: E402
from app.services.intent_cost import fetch_intent_cost  # noqa: E402


def _print_table(days: int, items: list[dict]) -> None:
    """中文表格:tokens 降序(服务端已排),首行标「← 最烧钱」;cost 缺失显示「未配置单价」。"""
    print(f"=== 按意图 token 花销(近 {days} 天,数据源 Langfuse)===")
    if not items:
        print("(窗口内没有带 intent tag 的 trace——先聊几句再来)")
        return
    print(f"{'意图':8s} {'请求数':>6s} {'总tokens':>10s} {'成本':>12s}")
    for i, row in enumerate(items):
        cost = "未配置单价" if row["cost"] is None else f"{row['cost']:.6f}"
        mark = "  ← 最烧钱" if i == 0 else ""
        print(f"{row['intent']:8s} {row['count']:>6d} {row['tokens']:>10,d} {cost:>12s}{mark}")


async def _run(days: int) -> int:
    settings = get_settings()
    if not langfuse_enabled(settings):
        print("Langfuse 未配置(.env 缺 LANGFUSE_PUBLIC_KEY/SECRET_KEY/BASE_URL),无账可查。",
              file=sys.stderr)
        return 1
    # 独立进程:进程内还没有任何 client(get_client() 会返回 disabled client),
    # 故经 build_langfuse 显式构造(它同时把实例登记进 SDK 资源表)。
    client, _handler = build_langfuse(settings)
    try:
        items = await fetch_intent_cost(client, days=days)
    except Exception as exc:  # noqa: BLE001 —— 命令行入口:给可读提示 + 非零退出
        print(f"Langfuse 意图成本查询失败:{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    _print_table(days, items)
    print("\nJSON:", json.dumps({"days": days, "items": items}, ensure_ascii=False))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="按意图统计 Langfuse 上的 token 花销")
    parser.add_argument("--days", type=int, default=7, help="统计窗口天数(默认 7)")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows 控制台中文
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(asyncio.run(_run(max(args.days, 1))))


if __name__ == "__main__":
    main()
