# scripts/classifier/classify_pool.py
"""旁路批量归类:捞未归类池行 → 一次 POST :8110/classify → 单事务写 topic_classifications。

用法: NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python scripts/classifier/classify_pool.py
        可选 --min-batch(默认 10)/--force(不足也跑)/--service(默认 http://127.0.0.1:8110)。
      在仓库根目录执行;每次跑都原子写 data/classifier/reports/classify_run.json。
前置: 推理服务已起(uv run --group ml python scripts/classifier/serve.py,探活 GET /healthz);
      MySQL 可用且 topic_classifications 表已建。
退出码: 0 = done / empty(池内没有未归类行)/ below_batch(待归类不足 --min-batch,提示加 --force);
       1 = 服务异常、返回条数与请求不等或写报告失败(重跑安全:已归类行不再捞,唯一键幂等)。

口径(为什么这么判):
- 文本三级回退与空文本排除由仓储 `list_unclassified` 负责;仓储只排严格空串 "",
  空白串(如 "   ")仍可能漏到本层——脚本再兜一层 strip,跳过并记 skipped,不喂模型。
- 服务返回条数与请求不等时 `zip(..., strict=True)` 当场抛 ValueError:错位标签一旦写库
  会被唯一键永久固化,宁可不写。
- 写库是单事务:`insert_many` 一次 commit,失败即整批回滚;唯一键兜底,已归类行不再捞,
  重跑不产生重复行。失败的那次 run 可直接原样重跑。
"""
import argparse
import asyncio
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx

# 脚本在 scripts/classifier/ 下直接运行时 sys.path[0] 是 scripts/classifier/,手动把仓库根加进来
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.config import get_settings  # noqa: E402
from app.db.engine import create_db_engine, create_session_factory  # noqa: E402
from app.repositories.topic_classifications import TopicClassificationsRepo  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO_ROOT / "data/classifier/reports"


async def classify_batch(client, service: str, texts: list[str]) -> list[dict]:
    """一次 POST `{service}/classify`,返回逐条 `{"labels", "scores"}`。

    `zip(..., strict=True)`:条数与请求不等当场抛 ValueError,绝不返回错位结果。
    """
    response = await client.post(f"{service.rstrip('/')}/classify", json={"texts": texts})
    response.raise_for_status()
    results = response.json()["results"]
    return [result for _, result in zip(texts, results, strict=True)]


def _write_report(report_dir: Path, report: dict) -> None:
    """原子写(同目录 .tmp + replace),面向人看,ensure_ascii=False。"""
    path = Path(report_dir) / "classify_run.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _finish(report_dir: Path, *, ran_at: str, status: str, pending: int, written: int,
            counts: dict, skipped: int) -> dict:
    report = {"ran_at": ran_at, "status": status, "pending": pending,
              "written": written, "counts": counts, "skipped": skipped}
    _write_report(report_dir, report)
    return report


async def _run(session_factory, client, *, service: str, min_batch: int, force: bool,
               report_dir: Path) -> dict:
    async with session_factory() as session:
        rows = await TopicClassificationsRepo(session).list_unclassified(limit=1000)

    ran_at = datetime.now().isoformat(timespec="seconds")
    sendable = [row for row in rows if row["text"].strip()]
    skipped = len(rows) - len(sendable)

    if not sendable:
        return _finish(report_dir, ran_at=ran_at, status="empty", pending=len(rows),
                       written=0, counts={}, skipped=skipped)
    if len(sendable) < min_batch and not force:
        return _finish(report_dir, ran_at=ran_at, status="below_batch", pending=len(rows),
                       written=0, counts={}, skipped=skipped)

    results = await classify_batch(client, service, [row["text"] for row in sendable])
    # 先统标签再写库:坏 results(缺 labels 等)在 commit 之前就炸,不会出现「已写库却报失败」
    counts = dict(Counter(label for result in results for label in result["labels"]))
    async with session_factory() as session:
        written = await TopicClassificationsRepo(session).insert_many([
            {"question_id": row["question_id"], "labels": result["labels"]}
            for row, result in zip(sendable, results, strict=True)
        ])
    return _finish(report_dir, ran_at=ran_at, status="done", pending=len(rows),
                   written=written, counts=counts, skipped=skipped)


async def run(session_factory, *, service: str = "http://127.0.0.1:8110", min_batch: int = 10,
              force: bool = False, client=None,
              report_dir: Path = Path("data/classifier/reports")) -> dict:
    """跑一轮批量归类,返回并落盘 `{ran_at, status, pending, written, counts, skipped}`。

    status:empty(没有待归类文本,含全为空白的情况)/ below_batch(不足 min_batch 且未 force,
    不调服务不写库)/ done。client 不传时自建 httpx.AsyncClient(60s 超时)。
    """
    report_dir = Path(report_dir)
    if client is not None:
        return await _run(session_factory, client, service=service, min_batch=min_batch,
                          force=force, report_dir=report_dir)
    async with httpx.AsyncClient(timeout=60) as owned:
        return await _run(session_factory, owned, service=service, min_batch=min_batch,
                          force=force, report_dir=report_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="旁路批量归类(捞未归类池行 → 调服务 → 写表)")
    parser.add_argument("--min-batch", type=int, default=10,
                        help="待归类少于此数且无 --force 时不跑(默认 10)")
    parser.add_argument("--force", action="store_true", help="不足 --min-batch 也照跑")
    parser.add_argument("--service", default="http://127.0.0.1:8110", help="推理服务根地址")
    args = parser.parse_args()

    async def _main() -> dict:
        engine = create_db_engine(get_settings())
        try:
            return await run(create_session_factory(engine), service=args.service,
                             min_batch=args.min_batch, force=args.force,
                             report_dir=REPORT_DIR)
        finally:
            await engine.dispose()

    try:
        report = asyncio.run(_main())
    except Exception as exc:  # noqa: BLE001 — 服务异常/条数不等/写报告失败统一非零退出
        print(f"归类失败:{type(exc).__name__}: {exc};若异常发生在写库之后,数据库可能已有本批"
              "结果,重跑是安全的(唯一键幂等)", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] == "below_batch":
        print(f"待归类 {report['pending']} 条,不足 --min-batch {args.min_batch};"
              "确认要跑请加 --force", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
