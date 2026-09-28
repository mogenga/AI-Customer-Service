# tests/test_mine_qa.py
"""挖矿链路:会话取数 → 分批抽取(monkeypatch LLM)→ 暂存 → 去重 → 入库 → Phase B。"""
import pytest
from sqlalchemy import select as sa_select

from app.db.models import ConversationORM, KnowledgeChunkORM, MessageORM
from app.jobs import mine_qa
from app.jobs.vectorize import VectorizeDeps, run_phase_b
from app.knowledge.milvus_store import KnowledgeVectorStore
from app.repositories.knowledge_chunks import KnowledgeChunkRepo
from tests.test_vectorize_job import FakeEmbedder

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _isolation(clean_knowledge_tables):
    yield


async def seed_conversations(session_factory):
    async with session_factory() as s:
        c1 = ConversationORM(user_id="it-u1")   # it- 前缀避开 seed 作业的 seed-% 命名空间(防 seed 运行误吞测试残骸)
        c2 = ConversationORM(user_id="it-u2")
        s.add_all([c1, c2])
        await s.flush()
        s.add_all([
            MessageORM(conversation_id=c1.id, role="user", content="会员积分怎么算?"),
            MessageORM(conversation_id=c1.id, role="assistant", content="消费1元积1分,有效期12个月。"),
            MessageORM(conversation_id=c1.id, role="user", content="支付失败怎么办?"),
            MessageORM(conversation_id=c1.id, role="assistant", content="检查余额与限额,或换支付方式。"),
            MessageORM(conversation_id=c2.id, role="user", content="哈哈哈"),
            MessageORM(conversation_id=c2.id, role="assistant", content="亲,有什么可以帮您?"),
        ])
        await s.commit()
        return [c1.id, c2.id]


async def test_load_conversations_groups_pairs(session_factory):
    cids = await seed_conversations(session_factory)
    async with session_factory() as s:
        convs = await mine_qa.load_conversations(s, min_user_turns=1)
        by_id = {c["conversation_id"]: c for c in convs}
        assert cids[0] in by_id
        transcript = by_id[cids[0]]["transcript"]
        assert "用户:" in transcript and "积分" in transcript


async def test_mine_once_dedup_and_vectorize(session_factory, milvus_client, monkeypatch):
    """canned JSON 顶替 LLM:两条独立 + 一条重复 + 一条与文档 chunk questions 撞车。"""
    client, collection = milvus_client
    cids = await seed_conversations(session_factory)   # 别忘了 await(评审抓过这个)
    # 先给知识库塞一条文档 chunk(questions 含「邮费是多少?」),验证跨表去重
    async with session_factory() as s:
        await KnowledgeChunkRepo(s).insert_chunks([
            KnowledgeChunkORM(category="商品FAQ", questions="邮费是多少?\n七天无理由退货要满足什么条件?",
                              answer="包邮。", content_type="faq", is_key_clause=0)
        ])

    canned = (
        '[{"question": "会员积分怎么算?", "answer": "消费1元积1分。"},'
        ' {"question": "支付失败怎么办?", "answer": "换支付方式。"},'
        ' {"question": "会员积分怎么算?", "answer": "重复问法。"},'
        ' {"question": "邮费是多少?", "answer": "与文档撞车,应被丢弃。"}]'
    )

    class FakeLLM:
        async def ainvoke(self, prompt):
            class R:
                text = canned
            return R()

    monkeypatch.setattr(mine_qa, "get_chat_model", lambda settings, temperature=None: FakeLLM())
    # 会话表是 persistent 共享库(含 ch02 评测残留的 guest 会话),mine_once 捞全库是设计本意;
    # 精确计数断言须滤到本测试 seed 的会话——包装真实取数(仍走 MessageRepo 真实 SQL 拼装),
    # 不删共享表数据(计划原稿假设会话表干净,与实况矛盾,此处修正)
    seeded, real_load = set(cids), mine_qa.load_conversations

    async def load_seeded_only(session, min_user_turns: int = 1):
        convs = await real_load(session, min_user_turns=min_user_turns)
        return [c for c in convs if c["conversation_id"] in seeded]

    monkeypatch.setattr(mine_qa, "load_conversations", load_seeded_only)
    store = KnowledgeVectorStore(client, collection, dim=8)
    await store.ensure_collection()
    monkeypatch.setattr(mine_qa, "get_embedder", lambda settings: FakeEmbedder())
    # dim=8 处理:mine_once 内部用 settings.embed_dim(1024)构造 Phase B deps,与 8 维 fake 不匹配;
    # 对策——包装 mine_qa.run_phase_b(调用点查找,须在 mine_once 之前 patch):换入 8 维 deps 后调真实现
    called = {}

    async def fake_phase_b(deps, progress=None):
        called["n"] = called.get("n", 0) + 1
        deps2 = VectorizeDeps(session_factory=deps.session_factory, store=deps.store,
                              embedder=FakeEmbedder(), dim=8, batch_size=deps.batch_size)
        return await run_phase_b(deps2, progress)

    monkeypatch.setattr(mine_qa, "run_phase_b", fake_phase_b)

    stats = await mine_qa.mine_once(session_factory, store, batch_sessions=10)
    assert stats["extracted"] == 4
    assert stats["kept"] == 2 and stats["discarded"] == 2       # 暂存内重复 1 + 撞文档 1
    assert stats["inserted"] == 2
    async with session_factory() as s:
        # mine_once 已把 Phase B 跑完,此刻应查 done 行而非 pending(pending_batch 必为空)
        mined = (await s.execute(
            sa_select(KnowledgeChunkORM).where(KnowledgeChunkORM.content_type == "mined_qa")
        )).scalars().all()
        assert len(mined) == 2
        assert all(r.category == "对话挖掘" and r.vectorize_status == "done" for r in mined)
    assert called["n"] == 1
