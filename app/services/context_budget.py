# app/services/context_budget.py
"""会话上下文预算:从模型窗口倒推滑窗与两层预算,并给启动自检判据(spec D7/D17)。

纯算术模块:不算 token(口径统一在 app/core/tokens.py)、无 I/O、无 LLM,
只消费 Settings 里的预算旋钮。公式(D7,全部取自 Settings,无硬编码常量):

    history = model_context_window − max_output_tokens − max_user_input_tokens
              − agent_max_steps × tool_result_max_tokens      # 本轮 ReAct 瞬时峰值
              − system_reserve_tokens − rerank_top_k × evidence_item_reserve_tokens
              − summary_reserve_tokens − safety_margin_tokens
    layer1  = int(history × layer1_ratio)          # int 截断,绝不 round
    layer2  = int(history × (1 − layer1_ratio))    # 同款截断

截断裁定(plan Review Focus #5):round(5650*0.7)=3955 而验收钉 3954,必须 int() 截断。
层 2 用 (1−ratio) 同款截断而非 history−layer1:演示配置下二者差 1(1695 vs 1696),
验收 2 逐字 grep「预算 1695」;双侧独立截断和至多少 1,预算偏保守,无害。

演示配置复算神圣(验收 2):18000/2000/2000/3/1200/5 → (history, layer1, layer2)
= (5650, 3954, 1695),tests/test_context_budget.py::test_demo_config_recursion 锁死。

启动自检判据(D17):history < max_user_input_tokens 即预算不足——历史连一轮
用户原话都装不下;报警文案逐字(insufficiency_message),滑窗为负时原样显示。
"""
from dataclasses import dataclass

from app.core.config import Settings


@dataclass(frozen=True)
class HistoryBudget:
    """窗口倒推结果:history 是历史滑窗总预算,layer1/layer2 是其两层切分。"""

    history: int
    layer1: int
    layer2: int


def compute_history_budget(settings: Settings) -> HistoryBudget:
    """按 D7 公式从窗口倒推滑窗与两层预算(纯算术,不读环境、不数 token)。"""
    history = (
        settings.model_context_window
        - settings.max_output_tokens          # 输出预留
        - settings.max_user_input_tokens      # 当前句预留
        - settings.agent_max_steps * settings.tool_result_max_tokens  # ReAct 峰值
        - settings.system_reserve_tokens
        - settings.rerank_top_k * settings.evidence_item_reserve_tokens
        - settings.summary_reserve_tokens
        - settings.safety_margin_tokens
    )
    layer1 = int(history * settings.layer1_ratio)       # int 截断,不 round
    layer2 = int(history * (1 - settings.layer1_ratio))  # 同款截断,见模块 docstring 裁定
    return HistoryBudget(history=history, layer1=layer1, layer2=layer2)


def is_insufficient(settings: Settings) -> bool:
    """启动自检判据:滑窗装不下最小一轮用户原话即不足(D17)。"""
    return compute_history_budget(settings).history < settings.max_user_input_tokens


def insufficiency_message(settings: Settings) -> str:
    """预算不足报警,D17 逐字文案;滑窗可为负,原样显示以便直读缺口。"""
    history = compute_history_budget(settings).history
    return (
        f"上下文预算不足:滑窗 {history} < 最小一轮 {settings.max_user_input_tokens},"
        "历史将装不下一轮,请调大 MODEL_CONTEXT_WINDOW 或调小预留"
    )


def budget_report(settings: Settings) -> str:
    """启动自检单行报告:窗口/各预留/滑窗/层1/层2 与数字,供日志与人读校准(D9)。"""
    b = compute_history_budget(settings)
    s = settings
    return (
        f"上下文预算:窗口={s.model_context_window} "
        f"输出预留={s.max_output_tokens} 当前句预留={s.max_user_input_tokens} "
        f"ReAct峰值={s.agent_max_steps}×{s.tool_result_max_tokens} "
        f"system预留={s.system_reserve_tokens} "
        f"证据预留={s.rerank_top_k}×{s.evidence_item_reserve_tokens} "
        f"梗概预留={s.summary_reserve_tokens} 安全余量={s.safety_margin_tokens} "
        f"→ 滑窗={b.history} 层1={b.layer1} 层2={b.layer2}"
    )
