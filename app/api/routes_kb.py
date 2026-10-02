# app/api/routes_kb.py
"""知识库录入页(/kb)后端:材料清单与切块预览、手工录入、向量化补 Pending、检索自测。

数据面全部复用 ch03 既有组件(KnowledgeChunkRepo / run_phase_b / embed_query /
KnowledgeVectorStore),本路由只做编排;embedder/store 懒构造(首调才建,闭包缓存,
与 tools/knowledge.py 同款),测试可注入 fake。
检索自测与 query_faq 在线路径逐环相同;向量化补 Pending 即对全部 pending 行跑一次 Phase B。
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.db.models import KnowledgeChunkORM
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.knowledge.embeddings import embed_query, get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.repositories.knowledge_chunks import KnowledgeChunkRepo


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

    @router.get("/materials")
    async def materials() -> list[dict]:
        """材料清单:按 (content_type, section 根) 分组统计。"""
        async with session_factory() as s:
            rows = await KnowledgeChunkRepo(s).list_all()
        groups: dict[str, dict] = {}
        for r in rows:
            root = (r.section_path or r.category or "未分组").split(" > ")[0]
            key = f"{r.content_type or 'unknown'}:{root}"
            g = groups.setdefault(key, {
                "key": key, "content_type": r.content_type or "unknown", "root": root,
                "chunk_count": 0, "done": 0, "pending": 0,
            })
            g["chunk_count"] += 1
            g["done" if r.vectorize_status == "done" else "pending"] += 1
        return sorted(groups.values(), key=lambda g: g["key"])

    @router.get("/chunks")
    async def chunks(content_type: str | None = None, root: str | None = None) -> list[dict]:
        """切块预览:按材料组过滤(可选),id 升序全量返回。"""
        async with session_factory() as s:
            rows = await KnowledgeChunkRepo(s).list_all()
        if content_type is not None:
            rows = [r for r in rows if (r.content_type or "unknown") == content_type]
        if root is not None:
            rows = [r for r in rows if (r.section_path or r.category or "未分组").split(" > ")[0] == root]
        return [{
            "id": r.id, "category": r.category, "questions": r.questions, "answer": r.answer,
            "section_path": r.section_path, "content_type": r.content_type,
            "is_key_clause": bool(r.is_key_clause), "vectorize_status": r.vectorize_status,
            "vector_id": r.vector_id, "prev_chunk_id": r.prev_chunk_id, "next_chunk_id": r.next_chunk_id,
        } for r in rows]

    class EntryIn(BaseModel):
        category: str
        questions: str
        answer: str
        content_type: str = "manual"
        section_path: str | None = None

    @router.post("/entries")
    async def add_entry(entry: EntryIn) -> dict:
        """手工录入:插一条 pending,向量化交给「补 Pending」。"""
        if not entry.category.strip() or not entry.questions.strip() or not entry.answer.strip():
            raise HTTPException(status_code=422, detail="category/questions/answer 均必填且不能为空白")
        from app.knowledge.texts import is_key_clause
        async with session_factory() as s:
            ids = await KnowledgeChunkRepo(s).insert_chunks([
                KnowledgeChunkORM(
                    category=entry.category.strip(), questions=entry.questions.strip(),
                    answer=entry.answer.strip(), section_path=entry.section_path,
                    content_type=entry.content_type, is_key_clause=int(is_key_clause(entry.answer)),
                    vectorize_status="pending",
                )
            ])
        return {"id": ids[0], "vectorize_status": "pending"}

    @router.post("/vectorize")
    async def vectorize() -> dict:
        """向量化补 Pending:对全部 pending 行跑一次 Phase B(embed → upsert → 回填 done)。"""
        embedder_, store_ = _real_deps()
        await store_.ensure_collection()
        deps = VectorizeDeps(
            session_factory=session_factory, store=store_, embedder=embedder_,
            dim=settings.embed_dim, batch_size=settings.embed_batch_size,
        )
        n = await run_phase_b(deps)
        return {"vectorized": n, "collection": store_.collection}

    class SearchIn(BaseModel):
        query: str
        top_k: int = 0  # 0 → 用 faq_top_k;上限 10

    @router.post("/search")
    async def search(body: SearchIn) -> dict:
        """检索自测:与 query_faq 在线路径逐环相同,额外回显状态供核对。"""
        if not body.query.strip():
            raise HTTPException(status_code=422, detail="query 不能为空")
        embedder_, store_ = _real_deps()
        vector = await embed_query(embedder_, body.query.strip(), settings.embed_dim)
        top_k = body.top_k if 1 <= body.top_k <= 10 else settings.faq_top_k
        ids = await store_.search_ids(vector, top_k)
        async with session_factory() as s:
            rows = await KnowledgeChunkRepo(s).get_by_ids(ids)
        return {"query": body.query.strip(), "top_k": top_k, "hits": len(rows), "results": [
            {"id": r.id, "question": r.questions, "answer": r.answer, "category": r.category,
             "section_path": r.section_path, "content_type": r.content_type,
             "vectorize_status": r.vectorize_status}
            for r in rows
        ]}

    return router
