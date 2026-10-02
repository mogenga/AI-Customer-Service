# app/api/routes_kb.py
"""知识库录入页(/kb)后端,五区块:
① 手工录入(贴 Markdown → dry-run 切块预览/查重 → 入库,可顺手向量化)
② 建库材料(data/knowledge/*.md 离线 dry-run 清单 + 看切块 + 一键建库)
③ 对话挖知识(种子/挖矿/暂存表逐条)
④ 向量化与双写(stats/补 pending/重建)
⑤ 检索自测(带相似度分)

数据面全部复用 ch03 既有组件(KnowledgeChunkRepo / chunk_document / run_phase_b /
embed_query / KnowledgeVectorStore / mine_qa / seed_conversations),本路由只做编排;
embedder/store 懒构造(首调才建,闭包缓存),测试可注入 fake。
"""
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.db.models import KnowledgeChunkORM
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.knowledge.chunker import chunk_document
from app.knowledge.embeddings import embed_query, get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.texts import is_key_clause, normalize_text
from app.repositories.knowledge_chunks import KnowledgeChunkRepo

DATA_DIR = Path("data/knowledge")
# 文件名(去扩展名)→ content_type;与 app/jobs/build_knowledge.py 同一张表
CONTENT_TYPE_BY_NAME = {"商品FAQ": "faq", "退货政策": "policy", "售后手册": "manual"}


def _content_type_for(path: Path) -> str:
    from app.jobs.build_knowledge import CONTENT_TYPE_BY_NAME
    return CONTENT_TYPE_BY_NAME.get(path.stem, "policy")


def _chunk_marks(chunks, existing: set[tuple[str, str, str]]) -> list[dict]:
    """dry-run 切块结果 → 逐块标记(关键条款/表格块/重复)。"""
    marks = []
    for c in chunks:
        marks.append({
            "key_clause": bool(c.is_key_clause),
            "table_block": c.answer.lstrip().startswith("|"),
            "duplicate": (normalize_text(c.category), normalize_text(c.questions),
                          normalize_text(c.answer)) in existing,
        })
    return marks


def _aggregate_flags(chunks, marks: list[dict]) -> dict:
    """切块质量聚合旗标:节数 / 表格拆分是否触发 / 句末重叠是否触发 / 关键条款与重复计数。"""
    headers: dict[str, int] = {}
    overlap = False
    for c, i in zip(chunks, range(len(chunks))):
        first = c.answer.lstrip().splitlines()[0] if c.answer.lstrip() else ""
        if first.startswith("|"):
            headers[first] = headers.get(first, 0) + 1
        if i > 0 and not overlap:
            tail = chunks[i - 1].answer[-120:]
            for j in range(len(tail)):
                if len(tail) - j >= 6 and c.answer.startswith(tail[j:]):
                    overlap = True
                    break
    return {
        "total": len(chunks),
        "sections": len({c.questions for c in chunks}),
        "table_split_triggered": any(v >= 2 for v in headers.values()),
        "overlap_triggered": overlap,
        "key_clauses": sum(1 for m in marks if m["key_clause"]),
        "table_blocks": sum(1 for m in marks if m["table_block"]),
        "duplicates": sum(1 for m in marks if m["duplicate"]),
    }


def create_kb_router(
    session_factory,
    settings: Settings | None = None,
    *,
    embedder=None,
    store: KnowledgeVectorStore | None = None,
) -> APIRouter:
    settings = settings or get_settings()
    state: dict = {"embedder": embedder, "store": store}

    def _real_deps():
        if state["embedder"] is None:
            state["embedder"] = get_embedder(settings)
        if state["store"] is None:
            from pymilvus import AsyncMilvusClient
            state["store"] = KnowledgeVectorStore(
                AsyncMilvusClient(settings.milvus_uri), settings.milvus_collection, settings.embed_dim
            )
        return state["embedder"], state["store"]

    router = APIRouter(prefix="/api/kb")

    # ── 顶部统计:双写一致性 ──
    @router.get("/stats")
    async def stats() -> dict:
        async with session_factory() as s:
            rows = await KnowledgeChunkRepo(s).list_all()
        _, store_ = _real_deps()
        milvus_count = await store_.count()
        pending = sum(1 for r in rows if r.vectorize_status == "pending")
        done = sum(1 for r in rows if r.vectorize_status == "done")
        return {
            "chunks": len(rows), "pending": pending, "done": done,
            "milvus_count": milvus_count,
            "key_clauses": sum(1 for r in rows if r.is_key_clause),
            "consistent": done == milvus_count,
        }

    # ── ① 手工录入:dry-run 预览 + 入库 ──
    class PreviewIn(BaseModel):
        text: str
        content_type: str = "policy"

    @router.post("/preview")
    async def preview(body: PreviewIn) -> dict:
        """dry-run 切块:不写库,返回逐块结果与质量旗标(含与库内既有块查重)。"""
        if not body.text.strip():
            raise HTTPException(status_code=422, detail="正文不能为空")
        chunks = chunk_document(body.text, content_type=body.content_type,
                                max_chars=settings.chunk_max_chars,
                                overlap_chars=settings.chunk_overlap_chars)
        async with session_factory() as s:
            existing = await KnowledgeChunkRepo(s).load_all_triples()
        marks = _chunk_marks(chunks, existing)
        return {
            "flags": _aggregate_flags(chunks, marks),
            "chunks": [{
                "section_path": c.section_path, "questions": c.questions, "answer": c.answer,
                "category": c.category, "chars": len(c.answer), **m,
            } for c, m in zip(chunks, marks)],
        }

    class EntryIn(BaseModel):
        text: str
        content_type: str = "policy"
        vectorize_after: bool = False

    @router.post("/entries")
    async def add_entry(body: EntryIn) -> dict:
        """按「问法 + 正文」指纹查重后入库(pending);可选顺手向量化。"""
        if not body.text.strip():
            raise HTTPException(status_code=422, detail="正文不能为空")
        chunks = chunk_document(body.text, content_type=body.content_type,
                                max_chars=settings.chunk_max_chars,
                                overlap_chars=settings.chunk_overlap_chars)
        if not chunks:
            raise HTTPException(status_code=422, detail="切不出任何块(正文可能全是标题)")
        async with session_factory() as s:
            repo = KnowledgeChunkRepo(s)
            existing = await repo.load_all_triples()
            fresh = [
                c for c in chunks
                if (normalize_text(c.category), normalize_text(c.questions),
                    normalize_text(c.answer)) not in existing
            ]
            skipped = len(chunks) - len(fresh)
            if fresh:
                await repo.insert_chunks([
                    KnowledgeChunkORM(
                        category=c.category, questions=c.questions, answer=c.answer,
                        section_path=c.section_path, content_type=body.content_type,
                        is_key_clause=int(c.is_key_clause), vectorize_status="pending",
                    )
                    for c in fresh
                ])
        vectorized = 0
        if body.vectorize_after and fresh:
            embedder_, store_ = _real_deps()
            await store_.ensure_collection()
            vectorized = await run_phase_b(VectorizeDeps(
                session_factory=session_factory, store=store_, embedder=embedder_,
                dim=settings.embed_dim, batch_size=settings.embed_batch_size,
            ))
        return {"total": len(chunks), "inserted": len(fresh), "skipped": skipped,
                "vectorized": vectorized}

    # ── ② 建库材料:dry-run 清单 / 看切块 / 一键建库 ──
    @router.get("/materials")
    async def materials() -> list[dict]:
        """data/knowledge/*.md 离线 dry-run:就地切块统计,不写库不碰 Milvus。"""
        out = []
        for md_path in sorted(DATA_DIR.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            chunks = chunk_document(text, content_type=_content_type_for(md_path),
                                    max_chars=settings.chunk_max_chars,
                                    overlap_chars=settings.chunk_overlap_chars)
            sections = len({c.questions for c in chunks})
            first_lines = [c.answer.lstrip().splitlines()[0]
                           for c in chunks if c.answer.lstrip().startswith("|")]
            table_split = any(first_lines.count(h) >= 2 for h in set(first_lines))
            out.append({
                "file": str(md_path).replace("\\", "/"), "name": md_path.name,
                "content_type": _content_type_for(md_path),
                "chars": len(text), "lines": text.count("\n") + 1,
                "chunk_count": len(chunks),
                "key_clauses": sum(1 for c in chunks if c.is_key_clause),
                "sections": sections, "table_split": table_split,
            })
        return out

    @router.get("/material_chunks")
    async def material_chunks(file: str) -> list[dict]:
        """「看切块」:指定文档就地切块(dry-run),逐块返回。"""
        md_path = Path(file)
        if not md_path.exists() or md_path.suffix != ".md":
            raise HTTPException(status_code=404, detail=f"文档不存在: {file}")
        chunks = chunk_document(md_path.read_text(encoding="utf-8"),
                                content_type=_content_type_for(md_path),
                                max_chars=settings.chunk_max_chars,
                                overlap_chars=settings.chunk_overlap_chars)
        return [{
            "section_path": c.section_path, "questions": c.questions, "answer": c.answer,
            "chars": len(c.answer), "key_clause": bool(c.is_key_clause),
            "table_block": c.answer.lstrip().startswith("|"),
        } for c in chunks]

    @router.post("/build")
    async def build() -> dict:
        """一键离线建库:文档切块 → pending → Phase B(与 make kb-build / CLI 同一函数)。"""
        from app.jobs.build_knowledge import main as build_main
        await build_main(data_dir=DATA_DIR, rebuild=False)
        async with session_factory() as s:
            rows = await KnowledgeChunkRepo(s).list_all()
        return {"chunks": len(rows),
                "done": sum(1 for r in rows if r.vectorize_status == "done")}

    @router.post("/rebuild")
    async def rebuild() -> dict:
        """清库重建:清空两库并 drop 集合,再全量建库(一次做完)。"""
        from app.jobs.build_knowledge import main as build_main
        await build_main(data_dir=DATA_DIR, rebuild=True)
        async with session_factory() as s:
            rows = await KnowledgeChunkRepo(s).list_all()
        return {"chunks": len(rows),
                "done": sum(1 for r in rows if r.vectorize_status == "done")}

    # ── ③ 对话挖知识 ──
    @router.get("/mine/stats")
    async def mine_stats() -> dict:
        from app.repositories.qa_staging import QaStagingRepo
        async with session_factory() as s:
            repo = QaStagingRepo(s)
            extracted = await repo.fetch_by_status("extracted")
            kept = await repo.fetch_by_status("kept")
            discarded = await repo.fetch_by_status("discarded")
        batches = len({r.batch_no for r in extracted + kept + discarded})
        return {"extracted": len(extracted), "kept": len(kept),
                "discarded": len(discarded), "batches": batches}

    @router.get("/mine/staging")
    async def mine_staging() -> list[dict]:
        from app.repositories.qa_staging import QaStagingRepo
        async with session_factory() as s:
            rows = await QaStagingRepo(s).fetch_by_status("extracted")
            kept = await QaStagingRepo(s).fetch_by_status("kept")
        return [{
            "id": r.id, "batch_no": r.batch_no, "status": r.status,
            "question": r.question, "answer": r.answer,
        } for r in rows + kept]

    @router.post("/mine/seed")
    async def mine_seed() -> dict:
        from app.jobs.seed_conversations import main as seed_main
        await seed_main()
        return {"ok": True}

    @router.post("/mine/run")
    async def mine_run() -> dict:
        """真 LLM 挖矿(分钟级):抽 QA → 暂存 → 去重 → pending → Phase B。"""
        from app.jobs.mine_qa import mine_once
        embedder_, store_ = _real_deps()
        await store_.ensure_collection()
        return await mine_once(session_factory, store_, settings.mine_batch_sessions)

    # ── ④ 向量化与双写 ──
    @router.post("/vectorize")
    async def vectorize() -> dict:
        embedder_, store_ = _real_deps()
        await store_.ensure_collection()
        n = await run_phase_b(VectorizeDeps(
            session_factory=session_factory, store=store_, embedder=embedder_,
            dim=settings.embed_dim, batch_size=settings.embed_batch_size,
        ))
        return {"vectorized": n, "collection": store_.collection}

    # ── ⑤ 检索自测(带相似度分)──
    class SearchIn(BaseModel):
        query: str
        top_k: int = 0  # 0 → 用 faq_top_k;上限 10

    @router.post("/search")
    async def search(body: SearchIn) -> dict:
        if not body.query.strip():
            raise HTTPException(status_code=422, detail="query 不能为空")
        embedder_, store_ = _real_deps()
        vector = await embed_query(embedder_, body.query.strip(), settings.embed_dim)
        top_k = body.top_k if 1 <= body.top_k <= 10 else settings.faq_top_k
        scored = await store_.search_with_scores(vector, top_k)
        async with session_factory() as s:
            rows = await KnowledgeChunkRepo(s).get_by_ids([i for i, _ in scored])
        scores = dict(scored)
        return {"query": body.query.strip(), "top_k": top_k, "hits": len(rows), "results": [
            {"id": r.id, "score": round(scores[r.id], 4), "question": r.questions,
             "answer": r.answer, "category": r.category, "section_path": r.section_path,
             "content_type": r.content_type}
            for r in rows
        ]}

    return router
