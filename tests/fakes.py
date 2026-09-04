# tests/fakes.py
"""测试用假模型:按脚本流式产出,可指定第几个 chunk 前抛错。"""
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


class ScriptedChatModel(BaseChatModel):
    pieces: list[str] = []
    fail_at: int | None = None  # 产出下标 i 前抛错;0 = 建连即失败,1 = 首块后失败

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _generate(self, messages: list[BaseMessage], **kwargs) -> ChatResult:
        if self.fail_at is not None:
            raise RuntimeError("upstream down" if self.fail_at == 0 else "upstream exploded")
        text = "".join(self.pieces)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    async def _astream(self, messages: list[BaseMessage], **kwargs):
        # langchain-core 1.x 契约:_astream 须产出 ChatGenerationChunk(基类取 .message 后往下游发 AIMessageChunk)
        for i, piece in enumerate(self.pieces):
            if self.fail_at is not None and i == self.fail_at:
                raise RuntimeError("upstream exploded")
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
