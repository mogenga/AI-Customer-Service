# app/jobs/mine_qa.py
"""挖矿 CLI:uv run python -m app.jobs.mine_qa [--loop N] [--clean]

流程(spec §6):会话分批 → LLM 抽 QA → 暂存(extracted)→ 整体去重(kept/discarded)
→ kept 入 knowledge_chunks(pending,category=对话挖掘,content_type=mined_qa)→ Phase B。
去重两层:暂存内部互去重 + 对全部已存行 questions 逐行匹配;归一化精确比对,不做语义去重。
常驻调度交给外部 cron/任务计划程序;--loop N 为进程内简化循环。
恢复语义:重跑为全量重抽;暂存去重保证正确性(idempotent),不省 LLM 成本;
temperature=0 下重抽问法漂移会以新行保留(spec §8 已接受)。
"""
import argparse
import asyncio
import json
import sys
import uuid
from datetime import datetime, timezone

from pymilvus import AsyncMilvusClient

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.db.engine import create_db_engine, create_session_factory
from app.db.models import KnowledgeChunkORM
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.knowledge.embeddings import get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.qa_extract import extract_qa_pairs
from app.knowledge.texts import is_key_clause, normalize_text
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from app.repositories.messages import MessageRepo
from app.repositories.qa_staging import QaStagingRepo

MINED_CATEGORY = "对话挖掘"
MINED_CONTENT_TYPE = "mined_qa"


async def load_conversations(session, min_user_turns: int = 1) -> list[dict]:
    return await MessageRepo(session).load_mining_conversations(min_user_turns=min_user_turns)


async def mine_once(session_factory, store: KnowledgeVectorStore, batch_sessions: int) -> dict:
    settings = get_settings()
    llm = get_chat_model(settings, temperature=0)
    async with session_factory() as s:
        convs = await load_conversations(s)
    stats = {"conversations": len(convs), "extracted": 0, "kept": 0, "discarded": 0,
             "inserted": 0, "vectorized": 0}

    for i in range(0, len(convs), batch_sessions):
        batch = convs[i : i + batch_sessions]
        batch_no = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]
        transcripts = "\n\n".join(f"【会话{c['conversation_id']}】\n{c['transcript']}" for c in batch)
        pairs = await extract_qa_pairs(llm, transcripts)
        ref = ",".join(str(c["conversation_id"]) for c in batch)
        if len(ref) > 250:
            # source_ref 列 VARCHAR(255):无界 join 在调大 batch_sessions 后必炸,且死在 LLM 花费之后;截断保护
            ref = ref[:250] + "..."
        async with session_factory() as s:
            # extract_qa_pairs 返回 [{"question","answer"}] 字典列表;仓虽已带 TypeError 防御,
            # 转元组仍是契约要求(T6-fix 后传 dict 会 raise 而非静默,但别靠防御写代码)
            await QaStagingRepo(s).insert_extracted(
                batch_no, ref,
                [(p["question"], p["answer"]) for p in pairs],
            )
        stats["extracted"] += len(pairs)
        # 产出率日志(T11 评审):0 对/N 会话是「解析静默失败/过泛化」的唯一可见信号
        print(f"[mine] 批 {batch_no}: {len(batch)} 会话 → 抽出 {len(pairs)} 对(产出率 {len(pairs)}/{len(batch)})")

    # 整体去重:暂存全部 extracted 拉平
    async with session_factory() as s:
        staging = QaStagingRepo(s)
        krepo = KnowledgeChunkRepo(s)
        rows = await staging.fetch_extracted()
        seen: set[str] = set()
        existing_q = await krepo.load_all_questions_lines()
        keep_ids, drop_ids = [], []
        for r in rows:
            key = normalize_text(r.question)
            if key in seen or key in existing_q:
                drop_ids.append(r.id)
            else:
                seen.add(key)
                keep_ids.append(r.id)
        await staging.mark(keep_ids, "kept")
        await staging.mark(drop_ids, "discarded")
        stats["kept"], stats["discarded"] = len(keep_ids), len(drop_ids)

        kept_rows = await staging.fetch_by_status("kept")
        fresh = [r for r in kept_rows if normalize_text(r.question) not in existing_q]
        if fresh:
            orms = [
                KnowledgeChunkORM(
                    category=MINED_CATEGORY, questions=r.question, answer=r.answer,
                    section_path=None, content_type=MINED_CONTENT_TYPE,
                    is_key_clause=int(is_key_clause(r.answer)), vectorize_status="pending",
                )
                for r in fresh
            ]
            ids = await KnowledgeChunkRepo(s).insert_chunks(orms)
            stats["inserted"] = len(ids)

    # Phase B(与建库共享)
    deps = VectorizeDeps(session_factory=session_factory, store=store, embedder=get_embedder(settings),
                         dim=settings.embed_dim, batch_size=settings.embed_batch_size)
    stats["vectorized"] = await run_phase_b(deps)
    return stats


async def main(loop_minutes: int | None = None, clean: bool = False) -> None:
    settings = get_settings()
    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)
    store = KnowledgeVectorStore(
        AsyncMilvusClient(settings.milvus_uri), settings.milvus_collection, settings.embed_dim
    )
    try:
        await store.ensure_collection()
        while True:
            stats = await mine_once(session_factory, store, settings.mine_batch_sessions)
            print("[done] " + json.dumps(stats, ensure_ascii=False))
            if clean:
                async with session_factory() as s:
                    await QaStagingRepo(s).clear()
                print("[clean] 暂存表已清空")
            if loop_minutes is None:
                break
            await asyncio.sleep(loop_minutes * 60)
    finally:
        await engine.dispose()


def cli() -> None:
    parser = argparse.ArgumentParser(description="历史对话挖知识 → 暂存 → 去重 → 入库 → 向量化")
    parser.add_argument("--loop", type=int, default=None, metavar="N", help="循环间隔分钟数(缺省跑一轮退出)")
    parser.add_argument("--clean", action="store_true", help="完成后清空暂存表")
    args = parser.parse_args()
    if args.loop is not None and args.loop < 1:
        # --loop 0/负数会让 sleep 退化为 0 → 紧循环刷 API,入口即拒
        parser.error("--loop 须 >= 1(分钟)")
    try:
        asyncio.run(main(loop_minutes=args.loop, clean=args.clean))
    except Exception as exc:
        print(f"[fatal] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    cli()
