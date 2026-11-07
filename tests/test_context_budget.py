# tests/test_context_budget.py
"""ch07 上下文预算单测(Task 3):窗口倒推公式 + 启动自检判据(spec D7/D17)。

核心是演示配置复算神圣:18000/2000/2000/3/1200/5 → (5650, 3954, 1695),
3954 = int(5650*0.7) 浮点截断(round 会得 3955,错)——plan Review Focus #5 钉死。
"""
from app.core.config import Settings
from app.services.context_budget import (
    budget_report,
    compute_history_budget,
    insufficiency_message,
    is_insufficient,
)


def _settings(**over):
    kw = {
        "_env_file": None,  # 屏蔽 .env:保证单测封闭,同 tests/test_config.py 口径
        "llm_base_url": "https://api.deepseek.com",
        "llm_api_key": "sk-test",
        "llm_model": "deepseek-chat",
        "llm_temperature": 0.7,  # 钉死:_env_file=None 不挡 os.environ,环境变量会盖掉字段默认值
    }
    kw.update(over)
    return Settings(**kw)


def test_demo_config_recursion():
    """演示配置复算(验收 2 神圣数):5650/3954/1695。

    3954 = int(5650*0.7) 浮点截断;1695 = int(5650*(1-0.7)) 同款截断,
    层 1+层 2 = 5649 ≤ 5650(至多少 1,保守无害)。
    """
    s = _settings(model_context_window=18000, max_output_tokens=2000, max_user_input_tokens=2000,
                  agent_max_steps=3, tool_result_max_tokens=1200, rerank_top_k=5)
    b = compute_history_budget(s)
    assert (b.history, b.layer1, b.layer2) == (5650, 3954, 1695)   # 3954 = int(5650*0.7) 浮点截断


def test_history_budget_frozen():
    """HistoryBudget 是 frozen dataclass:预算数字不许被下游顺手改。"""
    import dataclasses

    b = compute_history_budget(_settings())
    try:
        b.history = 1
        raised = False
    except dataclasses.FrozenInstanceError:
        raised = True
    assert raised


def test_default_config_sufficient():
    """默认配置(窗口 65536):滑窗为正且够装最小一轮 → 自检不报警。"""
    s = _settings()
    b = compute_history_budget(s)
    assert b.history > 0
    assert is_insufficient(s) is False


def test_insufficient_window_and_message():
    """window=6000(其余默认):滑窗倒推为负(6000−2000−2000−5×1200−900−5×230−900−1800
    = −8750)→ 判不足,报警文案含「上下文预算不足」且负数原样出现(D17)。"""
    s = _settings(model_context_window=6000)
    assert is_insufficient(s) is True
    msg = insufficiency_message(s)
    assert "上下文预算不足" in msg
    assert "-8750" in msg                       # 实际滑窗数,负号原样
    assert str(s.max_user_input_tokens) in msg  # 最小一轮 need


def test_budget_report_single_line_layers():
    """budget_report 单行、含窗口/滑窗/层1/层2 标签与数字。"""
    s = _settings()
    report = budget_report(s)
    assert "\n" not in report
    b = compute_history_budget(s)
    for label in ("窗口", "滑窗", "层1", "层2"):
        assert label in report
    assert str(b.history) in report
    assert str(b.layer1) in report
    assert str(b.layer2) in report
