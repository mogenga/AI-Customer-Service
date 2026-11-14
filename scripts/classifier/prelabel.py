# scripts/classifier/prelabel.py
"""批量预标:一句话 → 多标签主题(17 类,标签必须取术语表原文)。

Prompt 写死四件事(缺一条都会让预标噪声放大,黄金样例闸会直接把关):
1. 完整 17 类术语表(直接吃 `terminology_table()`,不在本文件手抄类目名);
2. 字面铁律:一句话字面提到几个诉求就打几个标签,不脑补类目关联——
   「买大了想退」→ 尺码 + 退换货;「这鞋买大了一码」→ 只标尺码;
3. 三组近邻边界:修归保修维修、退归退换货;运费管钱、物流管货;
   价保是补差价、优惠活动是券和满减;
4. 方言/错别字看穿字面认诉求(「退活」= 退货、「快弟」= 快递),标签仍写术语表原文。

标签卫生:结构化输出后丢弃术语表外的标签;去重后为空 → `["其他"]`;
调用异常打印可见告警并兜底 `["其他"]`——预标是数据流水线的一环,单条失败不中断整批。
"""
import asyncio
import sys
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# 脚本在 scripts/classifier/ 下直接运行时 sys.path[0] 是 scripts/classifier/,手动把仓库根加进来
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.taxonomy import TOPIC_NAMES, terminology_table  # noqa: E402

PRELABEL_PROMPT = f"""你是电商客服问题的主题标注员。给下面这句话打主题标签。

【类目表】共 17 类,标签必须取术语表类目名原文,一个字都不能改:
{terminology_table()}

【字面铁律】一句话字面提到几个诉求就打几个标签,一个不多一个不少;不脑补类目关联。
- 「买大了想退」:字面提到买大了(尺码)和想退(退换货)→ 标签 [尺码, 退换货]。
- 「这鞋买大了一码」:只提到大小(尺码),没提退换 → 只标 [尺码],不许因为"买大了常要退"就加退换货。

【近邻边界】最容易混的类目按下面口径分:
- 修归保修维修,退归退换货:「能修吗」「保修多久」标保修维修;「想退」「退款」标退换货。
- 运费管钱,物流管货:「运费谁出」「运费险怎么赔」标运费;「到哪了」「什么时候发货」标物流。
- 分清「问运费」和「要退货」:整句只在问钱由谁出(退货二字只是运费的类型修饰)→ 只标 [运费];
  先表达了要退、又问运费 → 标 [退换货, 运费]。
- 价保是补差价,优惠活动是券和满减:「刚买就降价,能补差价吗」标价保;「优惠券能和满减叠加吗」标优惠活动。

【方言/错别字】看穿字面认诉求,不要被写法带偏:「退活」按退货、「快弟」按快递、
「优惠卷」按优惠券、「发票台头」按发票抬头、「俺/咋整/中不中」照常理解;
认知诉求后,标签仍写术语表里的标准类目名原文。

【兜底】确实一个类目都对不上(转人工、闲聊、营业时间等)才标「其他」;能对上就标对应的类目,
不要把「其他」和其他类目一起打。

结果必须通过工具调用提交(填 labels 字段),不要用纯文本回答,也不要写解释。"""


class _Labeled(BaseModel):
    labels: list[str] = Field(description="这句话命中的主题类目名列表,只能取术语表原文;非空")


def _prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("human", PRELABEL_PROMPT + "\n\n用户这句话:{text}")])


def _sanitize(raw: _Labeled) -> list[str]:
    """丢弃术语表外标签并按术语表顺序去重;空 → `["其他"]`。"""
    hit = set(raw.labels) & set(TOPIC_NAMES)
    ordered = [name for name in TOPIC_NAMES if name in hit]
    return ordered or ["其他"]


async def prelabel_one(llm: BaseChatModel, text: str) -> list[str]:
    """单句预标:结构化输出 `_Labeled`,异常打印告警并兜底 `["其他"]`。"""
    # tool_choice="required":本地网关的推理模型偶尔不调工具、直接吐纯文本(如「[尺码]」),
    # with_structured_output 解析不到 tool_calls 就回 None;强制走工具通道才稳定。
    chain = _prompt() | llm.with_structured_output(
        _Labeled, method="function_calling", tool_choice="required")
    try:
        raw = await chain.ainvoke({"text": text})
    except Exception as exc:  # noqa: BLE001 — 单条预标失败不能中断整批
        print(f"[prelabel] 预标失败,兜底 [其他]:{text!r} —— {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        return ["其他"]
    if raw is None:      # 模型没走工具通道(强制 tool_choice 后理论上不再发生),同样要出声
        print(f"[prelabel] 模型未返回结构化结果,兜底 [其他]:{text!r}",
              file=sys.stderr, flush=True)
        return ["其他"]
    return _sanitize(raw)


async def prelabel_batch(llm: BaseChatModel, texts: list[str],
                         concurrency: int = 4) -> list[list[str]]:
    """批量预标,信号量限并发,返回顺序与输入一致。"""
    semaphore = asyncio.Semaphore(concurrency)

    async def _one(text: str) -> list[str]:
        async with semaphore:
            return await prelabel_one(llm, text)

    return await asyncio.gather(*(_one(text) for text in texts))
