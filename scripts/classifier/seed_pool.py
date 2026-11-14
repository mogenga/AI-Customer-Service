# scripts/classifier/seed_pool.py
"""灌池脚本(真实链路):17 类种子问题逐一走 POST /api/chat,统计落池行。

用法: NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python scripts/classifier/seed_pool.py --target 40
      可选 --base-url(默认 http://127.0.0.1:8000)/--user-id(默认 classifier-seed)/--only-class。
前置: 应用服务已在 --base-url 运行(uv run uvicorn app.main:app --port 8000),
      MySQL/Milvus/本地模型网关可用;知识库已建好。本脚本只读池表,不删任何行。
退出码: 0 = 池内新增达到 --target;1 = 种子问题全部发完仍未达标(打印未落池清单与原因)。

设计要点(为什么这么问、为什么这么判):
- 每条问题缺省 conversation_id → 新建会话,user_id 固定 classifier-seed 便于回溯;会话之间
  无历史,落池行按 conversation_id = int(meta.conversation_id) 精确归属,不靠文本猜。
- 图按意图分流:商品咨询/其他走知识路(检索闸 → 零召回/低分落池,图级证据闸 → 低分落池),
  退款退货/售后走售后子流程(政策口径最终也汇入检索闸);物流/订单走业务 Agent
  (正常作答,基本不落池)。所以种子问题一律写成政策/商品/售后政策口气,物流/订单/支付类
  问「能否改地址」「怎么赔」这类政策问法,不走「我的包裹到哪了」的单号问法。注意
  「订单修改」类的问法仍会被意图识别判成「订单」→ 业务路,该类天然难落池(实测 10 种问法
  0 落池),清单保留它们只为类目覆盖,不指望出池,报告里会如实记 0。
- 问「知识库没覆盖到的边角政策」而不是「库里写得很全的主干政策」:主干政策(如发货时效)
  证据分高、过闸、不落池;落池的是「政策存在但这一格没写」的缺口,正是飞轮要补的样本。
- 判定三源:SSE 的 low_conf 帧(检索闸真落池的信号)、reply kind=fallback(闸拦)、
  DB 行(最终事实源)。DB 有行才算落池;self_check(Agent 自评拒答)同样算——它也是
  真实低置信度样本,只是原因为「自评」。
- 发送顺序按类目轮转(每轮 17 类各一条),达标提前停时各类覆盖尽量均匀;
  种子清单自检 17 类每类 ≥3 条,不合规在发第一条请求前就抛。
- 不删行、不改行:重跑只是新增会话与新行;启动时只统计既有 classifier-seed 行作为基线。
- 顺序发送:本地模型网关单节点,并发会把每轮拖到更久;每轮 10-40s 属正常。
"""
import argparse
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
from sqlalchemy import text

# 脚本在 scripts/classifier/ 下直接运行时 sys.path[0] 是 scripts/classifier/,手动把仓库根加进来
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.config import get_settings  # noqa: E402
from app.core.taxonomy import TOPIC_NAMES  # noqa: E402
from app.db.engine import create_db_engine  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "data/classifier/seed_pool_report.json"
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_USER_ID = "classifier-seed"

# 17 类 × 3 条起(共 51+)。问法按「政策/商品知识」口径——见模块 docstring 的分流说明。
# 带「方言」「错别字」「多诉求」标记的约各占 10-15%,贴近真实用户原话(也是训练语料风格)。
# 以「知识库没覆盖到」的边角政策问法为主:答得出的政策题(如「发货时效是多久」)会过
# 证据闸、不落池——落池的是「政策存在但这一格没写」的缺口,这正是飞轮要补的样本。
SEED_QUESTIONS: list[dict] = [
    # 退换货
    {"text": "退活要自己付邮费吗", "class": "退换货"},                       # 错别字:退货
    {"text": "俺买的猫窝大了想退,咋整", "class": "退换货"},                  # 方言
    {"text": "退货运费补贴怎么领", "class": "退换货"},
    {"text": "退货要保留赠品吗", "class": "退换货"},
    {"text": "退款能退到微信零钱吗", "class": "退换货"},
    {"text": "拆封了还能退吗", "class": "退换货"},
    # 物流(政策口径,不追单号——追单号走业务 Agent,不落池)
    {"text": "物流一周没更新能补发吗", "class": "物流"},
    {"text": "快递能指定周末送货吗", "class": "物流"},
    {"text": "包裹丢了谁负责,能全额赔吗", "class": "物流"},                  # 多诉求
    {"text": "海外直邮清关一般要几天", "class": "物流"},
    # 尺码
    {"text": "猫窝的尺寸怎么选", "class": "尺码"},
    {"text": "加热垫 40x30 够两只猫用吗", "class": "尺码"},
    {"text": "猫爬架多高,家里层高够不够", "class": "尺码"},
    {"text": "这个猫砂盆适合几斤的猫", "class": "尺码"},
    # 发票
    {"text": "发票抬头开错了能重开吗", "class": "发票"},
    {"text": "下单后能改发票抬头吗", "class": "发票"},
    {"text": "能开增值税专用发票吗", "class": "发票"},
    {"text": "几笔订单能合并开一张发票吗", "class": "发票"},
    # 质量问题
    {"text": "收到货开胶了算质量问题吗", "class": "质量问题"},
    {"text": "商品有瑕疵能换吗", "class": "质量问题"},
    {"text": "运输途中破损了怎么处理", "class": "质量问题"},
    {"text": "用了一个月才坏算质量问题吗", "class": "质量问题"},
    # 运费
    {"text": "退货运费谁承担", "class": "运费"},
    {"text": "运费险理赔多久到账", "class": "运费"},
    {"text": "新疆西藏运费怎么算", "class": "运费"},
    {"text": "换货运费谁出", "class": "运费"},
    # 优惠活动
    {"text": "优惠券能和满减一起用吗", "class": "优惠活动"},
    {"text": "活动价买的还能再用券吗", "class": "优惠活动"},
    {"text": "店铺券和平台券能叠加吗", "class": "优惠活动"},
    {"text": "订单取消后优惠券会退回吗", "class": "优惠活动"},
    # 价保
    {"text": "价保怎么申请", "class": "价保"},
    {"text": "刚买就降价了能补差价吗", "class": "价保"},
    {"text": "保价期是多久", "class": "价保"},
    {"text": "赠品降价能价保吗", "class": "价保"},
    # 支付
    {"text": "支持花呗分期吗", "class": "支付"},
    {"text": "扣款重复了怎么处理", "class": "支付"},
    {"text": "能货到付款吗", "class": "支付"},
    {"text": "支付失败钱被扣了怎么办", "class": "支付"},
    # 订单修改(政策口径;带单号的改单走业务 Agent,不落池)
    {"text": "订单没发货能改收货地址吗", "class": "订单修改"},
    {"text": "下单后能改收货人电话吗", "class": "订单修改"},
    {"text": "改地址要收手续费吗", "class": "订单修改"},
    {"text": "订单取消后积分会退回来吗", "class": "订单修改"},
    # 库存补货
    {"text": "猫砂盆 Pro 有现货吗", "class": "库存补货"},
    {"text": "断货的商品多久补货", "class": "库存补货"},
    {"text": "能预约到货通知吗", "class": "库存补货"},
    {"text": "补货了会通知吗", "class": "库存补货"},
    # 商品信息
    {"text": "猫砂盆声音大不大", "class": "商品信息"},
    {"text": "饮水机耗电量多少", "class": "商品信息"},
    {"text": "喂食器能放冻干吗", "class": "商品信息"},
    {"text": "摄像头支持5G频段吗", "class": "商品信息"},
    # 保修维修
    {"text": "保修多久", "class": "保修维修"},
    {"text": "保修需要提供发票吗", "class": "保修维修"},
    {"text": "寄修要自己出邮费吗", "class": "保修维修"},
    {"text": "人为损坏怎么判定", "class": "保修维修"},
    # 账号
    {"text": "登录不上怎么办", "class": "账号"},
    {"text": "忘记密码了怎么找回", "class": "账号"},
    {"text": "怎么换绑手机号", "class": "账号"},
    {"text": "账号能注销吗", "class": "账号"},
    # 会员积分
    {"text": "会员积分能抵钱吗", "class": "会员积分"},
    {"text": "积分能转给别人吗", "class": "会员积分"},
    {"text": "会员等级会降级吗", "class": "会员积分"},
    {"text": "积分有效期多久", "class": "会员积分"},
    # 评价
    {"text": "晒单有奖励吗", "class": "评价"},
    {"text": "差评能删吗", "class": "评价"},
    {"text": "评价可以匿名吗", "class": "评价"},
    {"text": "追评在哪里写", "class": "评价"},
    # 其他
    {"text": "客服几点上班", "class": "其他"},
    {"text": "有实体店吗", "class": "其他"},
    {"text": "你们支持开发票吗,对了积分能抵现不", "class": "其他"},        # 多诉求
    {"text": "微信客服怎么加", "class": "其他"},
]


def _interleave_by_class(questions: list[dict]) -> list[dict]:
    """按类目轮转重排(每轮各取一条,类内保持原顺序)。

    为什么不是原序直发:达标即停,若前面几类问题多、后面几类排在队尾,提前达标就会
    让后几类一条都没发——轮转保证停在任何位置时,已覆盖的类目尽量多。
    """
    buckets: dict[str, list[dict]] = {}
    for item in questions:
        buckets.setdefault(item["class"], []).append(item)
    ordered: list[dict] = []
    round_index = 0
    while len(ordered) < len(questions):
        for name in TOPIC_NAMES:            # 固定按权威表顺序,不依赖 dict 插入序
            rows = buckets.get(name) or []
            if round_index < len(rows):
                ordered.append(rows[round_index])
        round_index += 1
    return ordered


def _check_covers_all_classes(questions: list[dict]) -> dict[str, int]:
    """自检:17 类每类 ≥3 条(类目名全部来自 TOPIC_NAMES,不手抄)。

    返回每类条数;缺类或不足 3 条直接抛 ValueError——种子清单本身就是交付物,
    不合规应当在发第一条请求之前就炸,而不是跑完几十分钟才发现。
    """
    counts: dict[str, int] = {name: 0 for name in TOPIC_NAMES}
    unknown: list[str] = []
    for item in questions:
        if item["class"] not in counts:
            unknown.append(item["class"])
        else:
            counts[item["class"]] += 1
    if unknown:
        raise ValueError(f"种子问题含未知类目:{sorted(set(unknown))}")
    short = {name: n for name, n in counts.items() if n < 3}
    if short:
        raise ValueError(f"以下类目不足 3 条:{short}")
    return counts


async def _pool_rows(engine, conversation_id: str) -> list[dict]:
    """按会话 id 查池行(只读):判定落池与否的唯一事实源。

    生产形态 cid 是 DB 数字串;万一拿到非数字形态(InMemory 的 c- 前缀等),
    池表 conversation_id 只会是 NULL/数字,没有可匹配的行 —— 直接返回空。
    """
    if not conversation_id.isdecimal():
        return []
    async with engine.connect() as conn:
        result = await conn.execute(
            text("SELECT id, source, reason FROM low_confidence_questions "
                 "WHERE conversation_id = :cid ORDER BY id"),
            {"cid": int(conversation_id)},
        )
        return [{"id": row[0], "source": row[1], "reason": row[2]} for row in result]


async def _count_seed_rows(engine, user_id: str) -> int:
    """既有 classifier-seed 行数(含历史轮次),启动时统计作基线,不删不改。"""
    async with engine.connect() as conn:
        result = await conn.execute(
            text("SELECT COUNT(*) FROM low_confidence_questions lc "
                 "JOIN conversations c ON c.id = lc.conversation_id "
                 "WHERE c.user_id = :uid"),
            {"uid": user_id},
        )
        return int(result.scalar() or 0)


async def _ask(client: httpx.AsyncClient, base_url: str, text_: str, user_id: str) -> dict:
    """发一条新会话消息,逐行解析 SSE;返回会话 id/帧类型收集/落池信号。"""
    out: dict = {"conversation_id": None, "frame_low_conf": False, "event_types": [],
                 "reply_kind": None, "error": None}
    async with client.stream("POST", f"{base_url}/api/chat",
                             json={"message": text_, "user_id": user_id}) as response:
        if response.status_code != 200:
            body = (await response.aread()).decode("utf-8", errors="replace")[:300]
            out["error"] = f"HTTP {response.status_code}: {body}"
            return out
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            try:
                event = json.loads(line[len("data: "):])
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            out["event_types"].append(kind)
            if kind == "meta":
                out["conversation_id"] = event.get("conversation_id")
            elif kind == "low_conf":
                out["frame_low_conf"] = True
            elif kind == "reply":
                out["reply_kind"] = event.get("kind")
            elif kind == "error":
                out["error"] = event.get("message")
            elif kind == "order_options":
                # 售后订单卡片(等用户点选):本轮挂起,不可能落池;按未落池记
                out["reply_kind"] = "order_card"
    return out


def _reason_of(result: dict, rows: list[dict]) -> str:
    """未落池原因:优先报错/卡片,再按帧面判断走了哪条路,最后落到行级原因。"""
    if result["error"]:
        return f"请求异常:{result['error']}"
    if result["conversation_id"] is None:
        return "未收到 meta 帧(会话 id 缺失)"
    if result["reply_kind"] == "order_card":
        return "售后订单卡片挂起(未落池)"
    if rows:
        return "落池:" + ";".join(f"{r['source']}:{(r['reason'] or '')[:40]}" for r in rows)
    if result["frame_low_conf"]:
        return "收到 low_conf 帧但未查到行(写库失败?)"
    has_sources = "sources" in result["event_types"]
    if has_sources:
        return "知识路证据过闸后正常作答(未落池)"
    if result["reply_kind"] == "fallback":
        return "兜底话术但未收到 low_conf 帧(空关键词/工具超时等未落池源)"
    return "业务路正常作答(走 Agent,未过检索闸)"


def _write_report(report: dict) -> None:
    """原子写(同目录 .tmp + replace),面向人看,ensure_ascii=False。"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = REPORT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(REPORT_PATH)


async def run(args) -> int:
    per_class_flags = _check_covers_all_classes(SEED_QUESTIONS)
    questions = _interleave_by_class(SEED_QUESTIONS)
    if args.only_class:
        questions = [q for q in questions if q["class"] == args.only_class]
        if not questions:
            print(f"无此类目:{args.only_class}")
            return 1

    settings = get_settings()
    engine = create_db_engine(settings)
    baseline = await _count_seed_rows(engine, args.user_id)
    print(f"基线:user_id={args.user_id} 既有池行 {baseline} 条;本次目标 {args.target} 条;"
          f"种子 {len(questions)} 条(17 类每类 ≥3:{per_class_flags})")

    pooled = 0            # 本次新落池行数
    attempted = 0
    not_pooled: list[dict] = []
    per_class: dict[str, dict] = {name: {"attempted": 0, "pooled": 0} for name in TOPIC_NAMES}
    started = time.monotonic()

    try:
        async with httpx.AsyncClient(timeout=180) as client:
            for question in questions:
                if baseline + pooled >= args.target:   # 池内总数(含历史轮次)达标即停
                    break
                text_ = question["text"]
                cls = question["class"]
                attempted += 1
                per_class[cls]["attempted"] += 1
                t0 = time.monotonic()
                try:
                    result = await _ask(client, args.base_url, text_, args.user_id)
                except Exception as exc:        # noqa: BLE001 — 单条失败不中断整轮灌池
                    result = {"conversation_id": None, "frame_low_conf": False,
                              "event_types": [], "reply_kind": None,
                              "error": f"{type(exc).__name__}: {exc}"}
                rows = (await _pool_rows(engine, result["conversation_id"])
                        if result["conversation_id"] else [])
                elapsed = time.monotonic() - t0
                if rows:
                    pooled += 1
                    per_class[cls]["pooled"] += 1
                else:
                    not_pooled.append({"text": text_, "reason": _reason_of(result, rows)})
                reason = _reason_of(result, rows)
                print(f"[{attempted}/{len(questions)}] {'POOLED' if rows else 'MISS  '} "
                      f"class={cls} cid={result['conversation_id']} {elapsed:.1f}s "
                      f"| {text_} | {reason}", flush=True)
    finally:
        await engine.dispose()

    report = {
        "ran_at": datetime.now().isoformat(timespec="seconds"),
        "target": args.target,
        "pooled": baseline + pooled,      # 池内总数(含历史轮次),与 Step 3 的验证 SQL 同口径
        "attempted": attempted,
        "per_class": per_class,
        "not_pooled": not_pooled,
    }
    _write_report(report)
    total = time.monotonic() - started
    print(f"\n完成:本次发送 {attempted} 条,新增落池 {pooled} 条,池内总数 {baseline + pooled} 条"
          f"(基线 {baseline}),未落池 {len(not_pooled)} 条,耗时 {total / 60:.1f} 分钟;"
          f"报告 {REPORT_PATH}")
    if baseline + pooled < args.target:
        print("未达标,未落池清单:")
        for item in not_pooled:
            print(f"  - {item['text']} —— {item['reason']}")
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="灌池脚本(真实 /api/chat 链路)")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--target", type=int, default=40)
    parser.add_argument("--user-id", default=DEFAULT_USER_ID)
    parser.add_argument("--only-class", default=None, help="只跑某一类(调试用)")
    args = parser.parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
