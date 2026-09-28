# evals/run_retrieval_eval.py
"""ch03 检索标注评估:≥10 条标注问法(含换说法),走与 query_faq 完全相同的检索路径。

前置:.env 配 EMBED_API_KEY;build_knowledge 已跑完。
跑:env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY uv run python evals/run_retrieval_eval.py
退出码:全过 0,有败 1。断言:目标块(section_path/category 含期望关键词)落在 top-K 内。
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymilvus import AsyncMilvusClient

from app.core.config import get_settings
from app.db.engine import create_db_engine, create_session_factory
from app.knowledge.embeddings import embed_query, get_embedder
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.repositories.knowledge_chunks import KnowledgeChunkRepo

# (问法, 目标信号:命中任一关键词即算召回)
CASES = [
    ("邮费是多少", ["邮费政策", "邮费是多少"]),
    ("运费怎么算", ["邮费政策", "邮费是多少"]),
    ("满多少包邮", ["邮费政策", "包邮"]),
    ("退货运费谁出", ["邮费政策", "退货邮寄费用"]),
    ("七天无理由退货要满足什么条件", ["七天无理由退货要满足什么条件", "退货总则"]),
    ("商品有问题怎么退", ["退货总则", "质量问题"]),
    ("退款多久到账", ["退货流程", "退款"]),
    ("发票怎么开", ["怎么开发票", "发票"]),
    ("你们多久能发货", ["多久发货", "发货"]),
    ("能指定用哪家快递吗", ["可以指定快递吗", "快递"]),
    ("破损了怎么赔", ["赔付标准", "商品破损"]),
    ("发货太慢了有赔偿吗", ["赔付标准", "发货超时"]),
]


async def main() -> int:
    settings = get_settings()
    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)
    embedder = get_embedder(settings)
    store = KnowledgeVectorStore(
        AsyncMilvusClient(settings.milvus_uri), settings.milvus_collection, settings.embed_dim
    )
    all_ok = True
    try:
        for q, signals in CASES:
            vector = await embed_query(embedder, q, settings.embed_dim)
            ids = await store.search_ids(vector, settings.faq_top_k)
            async with session_factory() as s:
                rows = await KnowledgeChunkRepo(s).get_by_ids(ids)
            blob = " ".join(f"{r.category} {r.questions} {r.section_path or ''}" for r in rows)
            hit = next((sig for sig in signals if sig in blob), None)
            all_ok &= hit is not None
            detail = f"命中[{hit}] ids={ids}" if hit else f"未命中 信号={signals} ids={ids} 取回={[r.questions for r in rows]}"
            print(f"[{'PASS' if hit else 'FAIL'}] {q} -> {detail}")
    finally:
        await engine.dispose()
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
