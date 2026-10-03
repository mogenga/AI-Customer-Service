# app/jobs/seed_conversations.py
"""演示数据 CLI:uv run python -m app.jobs.seed_conversations

向 conversations/messages 插 6 段多轮模拟对话(主题:会员积分/支付失败/改收货地址/
发票抬头重开/退货运费谁出——刻意含知识文档没有的主题,展示挖矿的增量价值;末段
闲聊+查订单作为抽取过滤的产出率对照)。
幂等机制:固定 user_id 前缀 seed-——先删 LIKE 'seed-%' 的旧会话(先查 id 删 messages,
再删会话)再插,可反复重跑不堆积。
"""
import asyncio

from sqlalchemy import delete, select

from app.core.config import get_settings
from app.db.engine import create_db_engine, create_session_factory
from app.db.models import ConversationORM, MessageORM

# (user_id, [(role, content), ...]);对话风格仿 evals/run_extraction_eval.py 的标注语料扩为多轮
SEED_CONVERSATIONS: list[tuple[str, list[tuple[str, str]]]] = [
    ("seed-u1", [  # 会员积分(文档没有)
        ("user", "你们会员积分怎么算的?"),
        ("assistant", "您好,消费 1 元累计 1 积分,积分可在兑换专区换优惠券。"),
        ("user", "积分会过期吗?"),
        ("assistant", "积分有效期 12 个月,到期自动清零,建议及时兑换。"),
        ("user", "好的,谢谢"),
        ("assistant", "不客气,感谢您的支持,欢迎随时咨询~"),
    ]),
    ("seed-u2", [  # 支付失败与溢收款(文档没有)
        ("user", "我付款一直失败怎么办?"),
        ("assistant", "请先检查银行卡余额与支付限额,若用第三方支付建议更换支付方式。"),
        ("user", "换了还是不行。"),
        ("assistant", "麻烦您提供订单号,我们人工核实后跟进处理。"),
        ("user", "我显示扣款成功但订单一直是待支付呢?"),
        ("assistant", "这种溢收款一般 1-3 个工作日原路退回,超时未退请联系人工核查。"),
    ]),
    ("seed-u3", [  # 改收货地址(文档没有)
        ("user", "收货地址填错了能改吗?"),
        ("assistant", "发货前可在订单页自助修改收货地址,每单限改一次。"),
        ("user", "已经发货了呢?"),
        ("assistant", "已发货无法自助修改,可联系快递改址,偏远地区可能产生改址费。"),
    ]),
    ("seed-u4", [  # 发票重开(文档只有「怎么开发票」,作废重开规则文档没有)
        ("user", "发票抬头写错了怎么办?"),
        ("assistant", "电子发票可在开出后 7 个工作日内申请作废重开,抬头以下单备注为准。"),
        ("user", "重开要收费吗?"),
        ("assistant", "不收费,当月内免费重开一次。"),
    ]),
    ("seed-u5", [  # 退货运费谁出(与文档「退换货运费承担」主题重叠,顺带验证跨表去重)
        ("user", "退货运费谁出?"),
        ("assistant", "质量问题退货运费由商家承担;七天无理由退货运费需您自行承担。"),
        ("user", "我有运费险呢?"),
        ("assistant", "有运费险的订单,退货成功后运费由保险公司按保额赔付。"),
    ]),
    ("seed-u6", [  # 闲聊+个性化查询(应被抽取过滤:没有可沉淀的规则)
        ("user", "在吗"),
        ("assistant", "在的,亲,有什么可以帮您?"),
        ("user", "帮我查下订单到哪了"),
        ("assistant", "好的,请提供订单号,我帮您查询物流。"),
    ]),
]


async def main() -> None:
    settings = get_settings()
    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)
    try:
        async with session_factory() as s:
            old = (await s.execute(
                select(ConversationORM).where(ConversationORM.user_id.like("seed-%"))
            )).scalars().all()
            if old:
                old_ids = [c.id for c in old]
                await s.execute(delete(MessageORM).where(MessageORM.conversation_id.in_(old_ids)))
                await s.execute(delete(ConversationORM).where(ConversationORM.id.in_(old_ids)))
                print(f"[clean] 已删除旧 seed 会话 {len(old_ids)} 段(id: {old_ids})")
            for uid, turns in SEED_CONVERSATIONS:
                conv = ConversationORM(user_id=uid)
                s.add(conv)
                await s.flush()          # 拿 id 再挂 messages
                s.add_all([
                    MessageORM(conversation_id=conv.id, role=role, content=content)
                    for role, content in turns
                ])
                print(f"[seed] 会话 {conv.id}({uid}):{len(turns)} 帧")
            await s.commit()
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
