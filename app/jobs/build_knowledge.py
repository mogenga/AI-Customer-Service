# app/jobs/build_knowledge.py
"""建库 CLI:uv run python -m app.jobs.build_knowledge [--rebuild]

Phase A:解析 data/knowledge/*.md → chunker → 归一化三元组查重 → 插 pending → 同文档串链
Phase B:调 vectorize.run_phase_b(可注入 deps 供测试;生产路径现场构造)
--rebuild:DELETE 清空 knowledge_chunks + drop Milvus 集合后重建(连挖矿入库 QA 一并清)。
"""
import argparse
import asyncio
import sys
from pathlib import Path

from pymilvus import AsyncMilvusClient

from app.core.config import get_settings
from app.db.engine import create_db_engine, create_session_factory
from app.db.models import KnowledgeChunkORM
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.knowledge.chunker import chunk_document
from app.knowledge.embeddings import get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.texts import normalize_text
from app.repositories.knowledge_chunks import KnowledgeChunkRepo

# 文件名(去扩展名)→ content_type;未列出的默认 policy
CONTENT_TYPE_BY_NAME = {"商品FAQ": "faq", "退货政策": "policy", "售后手册": "manual", "商品规格手册": "manual"}


def content_type_for(path: Path) -> str:
    return CONTENT_TYPE_BY_NAME.get(path.stem, "policy")


async def run_phase_b_quiet(deps: VectorizeDeps) -> int:
    """Phase B 薄封装(测试不打 progress 调用);main 注入分支复用。"""
    return await run_phase_b(deps)


async def phase_a(session_factory, data_dir: Path) -> int:
    """解析全部文档入库,返回新插入条数;重复三元组跳过(spec §5 Phase A 幂等)。

    编辑 .md 后未 --rebuild 的重跑:变更块旧新共存、链断裂,编辑文档后应走 --rebuild。
    已知极小窗口(T5 评审预警,接受):insert_chunks 已提交、link_neighbors 失败的话,
    重跑时这批 chunk 会被三元组查重跳过而永远失链;--rebuild 可恢复。演示级规模接受。
    """
    inserted = 0
    for md_path in sorted(data_dir.glob("*.md")):
        chunks = chunk_document(
            md_path.read_text(encoding="utf-8"),
            content_type=content_type_for(md_path),
            max_chars=get_settings().chunk_max_chars,
            overlap_chars=get_settings().chunk_overlap_chars,
        )
        async with session_factory() as session:
            repo = KnowledgeChunkRepo(session)
            existing = await repo.load_all_triples()
            fresh = [
                c for c in chunks
                if (normalize_text(c.category), normalize_text(c.questions), normalize_text(c.answer)) not in existing
            ]
            rows = [
                KnowledgeChunkORM(
                    category=c.category, questions=c.questions, answer=c.answer,
                    section_path=c.section_path, content_type=c.content_type,
                    is_key_clause=int(c.is_key_clause), vectorize_status="pending",
                )
                for c in fresh
            ]
            ids = await repo.insert_chunks(rows)
            await repo.link_neighbors(ids)
        inserted += len(ids)
        print(f"[phase-a] {md_path.name}: 解析 {len(chunks)} 块, 新入库 {len(ids)} 块")
    return inserted


async def phase_b(session_factory, store: KnowledgeVectorStore) -> int:
    settings = get_settings()
    deps = VectorizeDeps(
        session_factory=session_factory, store=store, embedder=get_embedder(settings),
        dim=settings.embed_dim, batch_size=settings.embed_batch_size,
    )
    return await run_phase_b(deps, progress=lambda n: print(f"[phase-b] 已向量化 {n} 块"))


async def main(data_dir: Path | None = None, rebuild: bool = False, deps_for_test: VectorizeDeps | None = None) -> None:
    """deps_for_test 非空时全部走注入件(session_factory/store 都不另建),生产路径才现场构造——
    否则测试会把 8 维 fake 向量推进 1024 维生产集合、--rebuild 会误 drop 生产集合(评审修复)。"""
    settings = get_settings()
    data_dir = data_dir or Path("data/knowledge")
    # 快失败卫语句:必须在 rebuild 清库之前——--data-dir 手滑时防「清空两库后零重建还 exit 0」
    if not data_dir.exists() or not any(data_dir.glob("*.md")):
        raise FileNotFoundError(f"知识目录不可用或缺 .md 文件: {data_dir.resolve()}")
    if deps_for_test is not None:
        session_factory, store = deps_for_test.session_factory, deps_for_test.store
        engine = None
    else:
        engine = create_db_engine(settings)
        session_factory = create_session_factory(engine)
        store = KnowledgeVectorStore(
            AsyncMilvusClient(settings.milvus_uri), settings.milvus_collection, settings.embed_dim
        )
    try:
        if rebuild:
            async with session_factory() as session:
                await KnowledgeChunkRepo(session).delete_all()
            await store.drop()
            print("[rebuild] MySQL 知识块与 Milvus 集合已清空(挖矿入库 QA 一并清,重跑 mine_qa 可恢复)")
        await store.ensure_collection()
        n = await phase_a(session_factory, data_dir)
        if deps_for_test is not None:
            n_vec = await run_phase_b_quiet(deps_for_test)
        else:
            n_vec = await phase_b(session_factory, store)
        print(f"[done] 集合 {store.collection} 嵌入 {settings.embed_model}: 新入库 {n} 块, 本次向量化 {n_vec} 块")
    finally:
        if engine is not None:
            await store.client.close()   # 仅生产分支:注入分支的 client 归测试 fixture 管
            await engine.dispose()


def cli() -> None:
    parser = argparse.ArgumentParser(description="知识库建库:Markdown → MySQL pending → Milvus")
    parser.add_argument("--rebuild", action="store_true", help="清空两库全量重建")
    parser.add_argument("--data-dir", default="data/knowledge")
    args = parser.parse_args()
    try:
        asyncio.run(main(data_dir=Path(args.data_dir), rebuild=args.rebuild))
    except Exception as exc:               # CLI 边界:打日志退非零,不打断栈给排障留证据
        print(f"[fatal] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    cli()
