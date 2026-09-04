# app/services/extraction_service.py
"""售后描述 → AfterSalesExtraction。真实效果由 evals/ 标注样例集验证(spec §7.2)。"""
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.core.config import Settings
from app.core.llm import get_chat_model
from app.prompts.extraction import build_extraction_prompt
from app.services.schemas import AfterSalesExtraction


class ExtractionService:
    """提取链必须惰性构建(首次 extract() 时),不能在 __init__ 里饿汉接线:

    with_structured_output 在 BaseLanguageModel 基类是 NotImplementedError,而测试注入的
    ScriptedChatModel 未覆写它 —— create_app 阶段就接线会把 T8 的全部路由测试炸掉。
    """

    def __init__(
        self,
        llm: BaseChatModel | None,
        settings: Settings,
        override_runnable: Runnable | None = None,
    ) -> None:
        self._llm = llm
        self._settings = settings
        self._override = override_runnable
        self._chain: Runnable | None = None

    def _get_chain(self) -> Runnable:
        if self._chain is None:
            if self._override is not None:
                self._chain = self._override
            else:
                structured = (
                    self._llm or get_chat_model(self._settings, temperature=0)
                ).with_structured_output(AfterSalesExtraction, method="function_calling")
                self._chain = build_extraction_prompt() | structured
        return self._chain

    def extract(self, text: str) -> AfterSalesExtraction:
        return self._get_chain().invoke({"text": text})
