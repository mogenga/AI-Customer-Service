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

    def with_structured_output(self, schema, **kwargs):
        self.calls.append({"schema": schema, **kwargs})
        return RunnableLambda(
            lambda _: AfterSalesExtraction(
                order_id="123", issue_type=IssueType.REFUND, expected_solution="退款"
            )
        )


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
