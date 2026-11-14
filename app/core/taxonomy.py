# app/core/taxonomy.py
"""全系统唯一一份 17 类权威表;数据处理、预标、训练、推理、评测、前端都 import 这里。

顺序即 label id:训练标签列、评测报告、分布接口、前端展示全部按 TOPIC_CLASSES 顺序,
任何文件不得手抄类目名。boundary 逐条写近邻口径(修归保修维修/退归退换货;
运费管钱/物流管货;价保是补差价/优惠活动是券和满减),预标与造数 prompt 直接吃
terminology_table(),边界说明进 prompt 才能让模型把近邻类分清。
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class TopicClass:
    name: str
    boundary: str          # 一句边界说明,写明与近邻类目的分工
    examples: tuple[str, ...]


TOPIC_CLASSES: tuple[TopicClass, ...] = (
    TopicClass("退换货", "退货、换货、退款怎么办;修归保修维修,退归这里",
               ("退货", "退款", "想退了", "七天无理由还能退不")),
    TopicClass("物流", "包裹到哪了、多久到、发货进度;运费管钱,物流管货",
               ("快递到哪了", "什么时候发货", "怎么还不动", "海外直邮")),
    TopicClass("尺码", "大小、码数合不合适",
               ("买大了", "尺寸多大", "偏码吗", "适合几斤的猫")),
    TopicClass("发票", "开票、抬头、报销凭证",
               ("开发票", "抬头开错了", "能开专票吗", "合并开票")),
    TopicClass("质量问题", "商品本身的毛病",
               ("开胶", "破了个洞", "有瑕疵", "电机坏了")),
    TopicClass("运费", "运费谁出、运费险理赔;运费管钱,物流管货",
               ("包邮吗", "退货运费谁承担", "运费险怎么赔")),
    TopicClass("优惠活动", "券和活动怎么用、能不能叠;价保是补差价、优惠活动是券和满减",
               ("优惠券", "满减", "活动价", "能叠加用吗")),
    TopicClass("价保", "买完降价了补不补差价;价保是补差价、优惠活动是券和满减",
               ("刚买就降价了", "能补差价吗", "保价期多久")),
    TopicClass("支付", "付款环节出的问题",
               ("付不了款", "花呗分期", "扣了两次钱", "货到付款")),
    TopicClass("订单修改", "下单之后改信息、取消订单",
               ("改地址", "改电话号码", "订单还能取消吗")),
    TopicClass("库存补货", "有没有货、什么时候补",
               ("有货吗", "断货了", "什么时候补货", "有现货吗")),
    TopicClass("商品信息", "材质、功能、用法",
               ("什么材质", "怎么洗", "怎么保存", "怎么选")),
    TopicClass("保修维修", "保修期限、维修换新;修归保修维修,退归退换货",
               ("保修多久", "坏了能修吗", "能换新吗")),
    TopicClass("账号", "登录、绑定、账号安全",
               ("登录不上", "忘了密码", "换绑手机号", "注销账号")),
    TopicClass("会员积分", "会员权益、积分怎么用",
               ("积分怎么用", "会员几级", "积分能抵钱吗")),
    TopicClass("评价", "评价、晒单的规则",
               ("评价怎么改", "追评在哪写", "晒单有奖励吗")),
    TopicClass("其他", "上面都对不上的,先兜底",
               ("转人工", "客服几点上班", "闲聊")),
)

TOPIC_NAMES: tuple[str, ...] = tuple(c.name for c in TOPIC_CLASSES)
LABEL2ID: dict[str, int] = {name: i for i, name in enumerate(TOPIC_NAMES)}
ID2LABEL: dict[int, str] = {i: name for name, i in LABEL2ID.items()}
NUM_CLASSES: int = len(TOPIC_CLASSES)


def terminology_table() -> str:
    """预标/造数 prompt 用的类目表文本,每行 `- 类目:边界说明(示例:a、b、c)`。"""
    return "\n".join(
        f"- {c.name}:{c.boundary}(示例:{'、'.join(c.examples)})"
        for c in TOPIC_CLASSES
    )
