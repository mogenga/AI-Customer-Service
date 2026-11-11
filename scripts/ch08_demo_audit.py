# scripts/ch08_demo_audit.py
"""工具执行引擎审计演示(验收 6):两个假工具走真 ToolRegistry + 真 ToolAuditRepo。

slow_read  —— 只读,永远睡过超时 → 引擎按暂时性故障重试 max_retries 次(审计 retry_count=2);
slow_write —— kind="write",同样睡过超时,但写操作恒 0 重试(审计 retry_count=0)。
两条终态行先落 tool_audit_logs,再按自己的 tool_call_id 查回来打印,最后清理自己写下的
行(重复运行不累积)。

用法: PYTHONIOENCODING=utf-8 uv run python scripts/ch08_demo_audit.py
前置: docker compose up -d,再建审计表(compose 的 initdb 只挂 ch02/ch03,本表须手工灌):
      docker exec -i cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service < sql/ch08.sql
退出码: 0 = 两行符合预期;1 = 连库/断言失败。
"""
import asyncio
import sys
from pathlib import Path

import sqlalchemy as sa
from langchain_core.tools import tool
from sqlalchemy import delete

# 脚本在 scripts/ 下直接运行时 sys.path[0] 是 scripts/,手动把仓库根加进来才能 import app.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings  # noqa: E402
from app.db.engine import create_db_engine, create_session_factory  # noqa: E402
from app.db.models import ToolAuditLogORM  # noqa: E402
from app.tools.audit import ToolAuditRepo  # noqa: E402
from app.tools.catalog import ToolSpec  # noqa: E402
from app.tools.registry import ToolRegistry  # noqa: E402

DEMO_TIMEOUT_SECONDS = 0.1
DEMO_MAX_RETRIES = 2
DEMO_SLEEP_SECONDS = 5.0          # 远大于超时,保证每次尝试都超时
READ_CALL_ID = "ch08_demo_read"
WRITE_CALL_ID = "ch08_demo_write"


@tool
async def slow_read(text: str) -> str:
    """慢只读工具(演示用):永远超时。Args: text: 文本"""
    await asyncio.sleep(DEMO_SLEEP_SECONDS)
    return text


@tool
async def slow_write(text: str) -> str:
    """慢写工具(演示用):永远超时。Args: text: 文本"""
    await asyncio.sleep(DEMO_SLEEP_SECONDS)
    return text


def _specs() -> dict[str, ToolSpec]:
    return {
        "slow_read": ToolSpec.make(slow_read, kind="read"),
        "slow_write": ToolSpec.make(slow_write, kind="write"),
    }


async def _cleanup(session_factory) -> None:
    async with session_factory() as session:
        await session.execute(delete(ToolAuditLogORM).where(
            ToolAuditLogORM.tool_call_id.in_([READ_CALL_ID, WRITE_CALL_ID])))
        await session.commit()


async def run() -> int:
    settings = get_settings()
    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)
    try:
        await _cleanup(session_factory)      # 上次异常退出的残留先清掉
        registry = ToolRegistry(
            [slow_read, slow_write],
            timeout_seconds=DEMO_TIMEOUT_SECONDS,
            max_retries=DEMO_MAX_RETRIES,
            retry_delay_seconds=0.0,          # 演示只要 retry_count,不耗等待
            specs=_specs(),
            audit=ToolAuditRepo(session_factory).log,
        )
        read_msg, read_ok = await registry.execute(
            {"name": "slow_read", "args": {"text": "hi"}, "id": READ_CALL_ID})
        write_msg, write_ok = await registry.execute(
            {"name": "slow_write", "args": {"text": "hi"}, "id": WRITE_CALL_ID},
            confirmed=True)                   # 写工具需确认后才真正尝试执行(才会超时)
        print(f"slow_read  ok={read_ok}  result={read_msg.content}")
        print(f"slow_write ok={write_ok} result={write_msg.content}")

        async with session_factory() as session:
            rows = (await session.execute(
                sa.select(ToolAuditLogORM)
                .where(ToolAuditLogORM.tool_call_id.in_([READ_CALL_ID, WRITE_CALL_ID]))
                .order_by(ToolAuditLogORM.id))).scalars().all()
            print(f"tool_call_id={READ_CALL_ID} / {WRITE_CALL_ID}")
            print(f"{'tool_name':<12}{'status':<8}{'retry_count':<13}{'duration_ms'}")
            for row in rows:
                print(f"{row.tool_name:<12}{row.status:<8}{row.retry_count:<13}{row.duration_ms}")

        by_name = {row.tool_name: row for row in rows}
        problems = []
        if set(by_name) != {"slow_read", "slow_write"}:
            problems.append(f"审计行不是两条: {sorted(by_name)}")
        if by_name.get("slow_read") and (
                by_name["slow_read"].status != "超时"
                or by_name["slow_read"].retry_count != DEMO_MAX_RETRIES):
            problems.append(f"slow_read 预期 超时/retry_count={DEMO_MAX_RETRIES},"
                            f"实得 {by_name['slow_read'].status}/{by_name['slow_read'].retry_count}")
        if by_name.get("slow_write") and (
                by_name["slow_write"].status != "超时"
                or by_name["slow_write"].retry_count != 0):
            problems.append(f"slow_write 预期 超时/retry_count=0,"
                            f"实得 {by_name['slow_write'].status}/{by_name['slow_write'].retry_count}")
        if read_ok or write_ok:
            problems.append("两个假工具都应执行失败")
        if problems:
            print("FAIL: " + "; ".join(problems))
            return 1
        print("PASS: slow_read retry_count=2 / slow_write retry_count=0")
        return 0
    except Exception as exc:      # noqa: BLE001 —— 连库失败等一律演示失败退出码
        print(f"FAIL: {type(exc).__name__}: {exc}")
        return 1
    finally:
        try:
            await _cleanup(session_factory)
        finally:
            await engine.dispose()


def main() -> None:
    sys.exit(asyncio.run(run()))


if __name__ == "__main__":
    main()
