# app/jobs/vectorize.py
"""Phase B 共享循环:pending 捞批 → embed → Milvus upsert → 事务回填置 done。

幂等闭环(spec §5):批内顺序 embed → upsert → backfill;
中断后重跑,pending 捞批自动捡起,Milvus 同 pk upsert 覆盖。
坏向量(维度/非空校验不过)抛 EmbeddingInvalidError → 整个 Phase B 失败退出,重跑兜底。
"""
from dataclasses import dataclass

from app.knowledge.embeddings import embed_texts
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.knowledge.texts import build_vector_text
from app.repositories.knowledge_chunks import KnowledgeChunkRepo


@dataclass
class VectorizeDeps:
    session_factory: object
    store: KnowledgeVectorStore
    embedder: object
    dim: int
    batch_size: int = 64


async def run_phase_b(deps: VectorizeDeps, progress=None) -> int:
    total = 0
    while True:
        async with deps.session_factory() as session:
            repo = KnowledgeChunkRepo(session)
            rows = await repo.pending_batch(deps.batch_size)
            if not rows:
                break
            texts = [build_vector_text(r.category, r.questions, r.answer) for r in rows]
            vectors = await embed_texts(deps.embedder, texts, deps.dim)
            # ch04 v2 schema:全字段写(id/text/vector/category),sparse 服务端 BM25 Function 从 text 生成
            await deps.store.upsert_full([r.id for r in rows], texts, vectors,
                                         [r.category for r in rows])
            await repo.backfill_done([(r.id, str(r.id)) for r in rows])
            total += len(rows)
            if progress:
                progress(total)
    return total
