# tests/test_extraction_service.py
from langchain_core.runnables import RunnableLambda

from app.core.config import Settings
from app.services.extraction_service import ExtractionService
from app.services.schemas import AfterSalesExtraction, IssueType
from tests.fakes import ScriptedChatModel


class SpyStructuredLLM(ScriptedChatModel):
    # pydantic 子类挂自定义属性须用类字段声明(逐实例深拷贝的 list 默认值),
    # 不能在自定义 __init__ 里 self.calls = ...(未声明字段触发校验错)。
    calls: list = []
    seen_inputs: list = []  # 结构化 runnable 收到的链上游输入(钉 prompt 组合)

    def with_structured_output(self, schema, **kwargs):
        self.calls.append({"schema": schema, **kwargs})

        def _capture(inp):
            self.seen_inputs.append(inp)
            return AfterSalesExtraction(
                order_id="123", issue_type=IssueType.REFUND, expected_solution="退款"
            )

        return RunnableLambda(_capture)


def test_extraction_service_wires_structured_output():
    llm = SpyStructuredLLM(pieces=[])
    settings = Settings(
        _env_file=None, llm_base_url="https://api.deepseek.com", llm_api_key="k", llm_model="m"
    )
    service = ExtractionService(llm=llm, settings=settings)
    result = service.extract("我要退款")
    assert isinstance(result, AfterSalesExtraction)
    assert result.issue_type == IssueType.REFUND
    # 接线断言:显式 function_calling,schema 是 AfterSalesExtraction
    call = llm.calls[0]
    assert call["schema"] is AfterSalesExtraction
    assert call["method"] == "function_calling"
    # 用户文本确实经提取 prompt 渲染后流入结构化 runnable。
    # 钉两个突变体:丢掉 build_extraction_prompt()|(裸 dict 也有原文,须查模板标记)、
    # 以及渲染时不注入 {text}(有模板没原文)。
    assert len(llm.seen_inputs) == 1
    rendered = "".join(str(m.content) for m in llm.seen_inputs[0].messages)
    assert "字段定义" in rendered  # 提取 prompt 模板确实在链里
    assert "我要退款" in rendered  # 用户文本确实注入 {text}


def test_fallback_builds_model_with_temperature_zero(monkeypatch):
    # Task 10 评估脚本走 llm=None 回退分支;钉死 temperature=0(spec §5.3)
    captured: dict = {}

    def _stub(settings, temperature=None):
        captured["temperature"] = temperature

        class _Inner(ScriptedChatModel):
            calls: list = []

            def with_structured_output(self, schema, **kwargs):
                self.calls.append({"schema": schema, **kwargs})
                return RunnableLambda(
                    lambda _: AfterSalesExtraction(
                        order_id=None, issue_type=IssueType.OTHER, expected_solution=None
                    )
                )

        return _Inner(pieces=[])

    monkeypatch.setattr("app.services.extraction_service.get_chat_model", _stub)
    settings = Settings(
        _env_file=None, llm_base_url="https://x", llm_api_key="k", llm_model="m"
    )
    service = ExtractionService(llm=None, settings=settings)
    result = service.extract("随便说说")
    assert captured["temperature"] == 0
    assert isinstance(result, AfterSalesExtraction)
