# scripts/verify_flywheel_prompts.py
"""飞轮两段 prompt 的标注样例验证(非 TDD 口径,spec §7 / D13 / D14)。

8 条口语问题(含情绪、错别字、多意图)走真模型标准化,逐条判定「保义、可检索、≤200 字」;
6 组查重样例(3 组同义、3 组不同)走真模型判重,逐条判定是否判对。
判定用可复现的硬规则,不请第二个模型当裁判:
  标准化通过 = 长度 ≤200 且 含全部核心词(保义)且 不含口语情绪词(可检索性)且 句末问句 ≤1 个(单句)
  查重通过 = 返回的 duplicate_id 与标注期望一致
退出码:标准化 ≥7/8 且查重 6/6 → 0,否则 1(某条上游异常也记为不通过并打印异常)。

用法: uv run python scripts/verify_flywheel_prompts.py
"""
import asyncio
import sys
from pathlib import Path

# 脚本在 scripts/ 下直接运行时 sys.path[0] 是 scripts/,手动把仓库根加进来才能 import app.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings  # noqa: E402
from app.core.llm import get_chat_model  # noqa: E402
from app.services.flywheel import dedup_question, normalize_question  # noqa: E402

MAX_QUESTION_CHARS = 200
PASS_RATIO_MIN = 7          # 标准化 8 条至少过 7 条
# 口语/情绪词:标准 FAQ 问题里不该出现(prompt 约束「不含口语、语气词或情绪表达」)
COLLOQUIAL = ("咋", "啥", "呀", "啊", "呗", "啦", "气死", "烦死", "这破", "那个")
# 句末终止符多于 1 个 = 多句(prompt 要求单句);全半角都要认,否则模型吐「！」「？」
# 时判定器漏判。计数走 set(TERMINATORS) 去重,同一字符不会因表里重复而数两次
TERMINATORS = ("。", "！", "？", "!", "?", "~")

# (原始口语问题, 核心词同义组:每组至少命中一个才算保义)
NORMALIZE_SAMPLES = [
    ("这破猫砂盆刚用两天就坏了,气死,能退不", [["猫砂盆"], ["退"]]),
    ("我买的那个自动喂食器,老是卡粮咋整啊", [["喂食器"], ["卡粮"]]),
    ("猫纱盆里的沙子怎么换啊", [["猫砂盆"], ["换", "更换"]]),      # 错别字「纱」应被纠正
    ("退货要自己付邮费吗还是你们出", [["退货"], ["邮费", "运费"]]),
    ("下单了但是不想要了咋取消订单啊", [["取消"], ["订单"]]),
    ("发票能不能开?我买了三样东西能合并开一张吗", [["发票"]]),   # 多意图:只取主要问题
    ("你们这个饮水机不出水了,是不是坏了,能修吗", [["饮水机"], ["不出水"]]),
    ("那个...我手机号换了,收不到验证码登不上去", [["验证码"]]),
]

# (待查重的标准问题, 候选 [(id, 标准问题)], 期望 duplicate_id)
DEDUP_GROUPS = [
    ("猫砂盆怎么退货",
     [(11, "自动猫砂盆如何申请退货"), (12, "猫砂盆怎么换货"), (13, "猫砂盆怎么清洗")], 11),
    ("发票怎么开具",
     [(21, "订单多久发货"), (22, "如何开具发票"), (23, "发票丢失怎么办")], 22),
    ("退款多久到账",
     [(31, "退款到账时间是多久"), (32, "退款怎么申请"), (33, "退款能退到哪里")], 31),
    ("退款怎么申请",
     [(41, "换货怎么申请"), (42, "退款多久到账"), (43, "发票怎么开具")], None),
    ("发货运费谁承担",
     [(51, "退货运费谁承担"), (52, "发货时效多久"), (53, "怎么申请退款")], None),
    ("饮水机不出水怎么办",
     [(61, "猫砂盆报错怎么办"), (62, "喂食器卡粮怎么办"), (63, "摄像头离线怎么办")], None),
]


def judge_normalized(raw: str, normalized: str, required: list[list[str]]) -> tuple[bool, list[str]]:
    """保义(每组同义词至少命中一个)+ 可检索(≤200 字、无口语词、单句)+ 确有改写。"""
    problems = []
    if not normalized or len(normalized) > MAX_QUESTION_CHARS:
        problems.append(f"长度 {len(normalized)} 不在 1..{MAX_QUESTION_CHARS}")
    missing = ["/".join(group) for group in required
               if not any(word in normalized for word in group)]
    if missing:
        problems.append(f"丢核心词 {missing}")
    hits = [w for w in COLLOQUIAL if w in normalized]
    if hits:
        problems.append(f"含口语情绪词 {hits}")
    if sum(normalized.count(t) for t in set(TERMINATORS)) > 1:
        problems.append("非单句(多个句末终止符)")
    if normalized == raw:
        problems.append("与原话相同(未标准化)")
    return (not problems), problems


async def run() -> int:
    settings = get_settings()
    model = settings.flywheel_model or settings.llm_model
    print(f"模型: {model}  base_url={settings.llm_base_url}")
    llm = get_chat_model(settings, temperature=0, model=model)

    print(f"\n== 标准化({len(NORMALIZE_SAMPLES)} 条)==")
    norm_pass = 0
    for i, (raw, required) in enumerate(NORMALIZE_SAMPLES, start=1):
        try:
            normalized, answer = await normalize_question(llm, raw)
            ok, problems = judge_normalized(raw, normalized, required)
            detail = "PASS" if ok else "FAIL " + "; ".join(problems)
        except Exception as exc:    # noqa: BLE001 — 上游异常按不通过记,继续跑完其余样例
            normalized, answer, ok = "", None, False
            detail = f"FAIL 上游异常 {type(exc).__name__}: {exc}"
        norm_pass += ok
        print(f"[{i}] {detail}")
        print(f"    raw        : {raw}")
        print(f"    normalized : {normalized}")
        print(f"    示例答案   : {answer}")

    print(f"\n== 查重({len(DEDUP_GROUPS)} 组)==")
    dedup_pass = 0
    for i, (question, pairs, expected) in enumerate(DEDUP_GROUPS, start=1):
        candidates = [{"id": cid, "normalized_question": q} for cid, q in pairs]
        try:
            got = await dedup_question(llm, question, candidates)
            ok = got == expected
            detail = "PASS" if ok else f"FAIL 期望 {expected} 实得 {got}"
        except Exception as exc:    # noqa: BLE001 — 同上,记不通过
            got, ok = "<异常>", False
            detail = f"FAIL 上游异常 {type(exc).__name__}: {exc}"
        dedup_pass += ok
        print(f"[{i}] {detail}")
        print(f"    问题   : {question}")
        print(f"    候选   : {[(cid, q) for cid, q in pairs]}")
        print(f"    模型返回: {got}")

    print(f"\n标准化通过 {norm_pass}/{len(NORMALIZE_SAMPLES)}"
          f"(要求 ≥{PASS_RATIO_MIN});查重通过 {dedup_pass}/{len(DEDUP_GROUPS)}(要求全对)")
    all_ok = norm_pass >= PASS_RATIO_MIN and dedup_pass == len(DEDUP_GROUPS)
    print("RESULT: " + ("PASS" if all_ok else "FAIL"))
    return 0 if all_ok else 1


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows 控制台中文
    sys.exit(asyncio.run(run()))


if __name__ == "__main__":
    main()
