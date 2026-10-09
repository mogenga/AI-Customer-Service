# tests/fakes.py
"""测试用假模型:按脚本流式产出,可指定第几个 chunk 前抛错。

ch01 契约(pieces/fail_at)原样保留;ch02 扩展:
  scripted: 非空时按次序整条返回(优先于 pieces),用于模拟含 tool_calls 的多步回答;
  binds:    每次 bind_tools 收到的工具列表快照(编排层二次调用不绑工具的观测点);
  seen:     每次 _astream 收到的消息快照(回灌消息的观测点)。
"""
import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


class ScriptedChatModel(BaseChatModel):
    pieces: list[str] = []
    fail_at: int | None = None  # 产出下标 i 前抛错;0 = 建连即失败,1 = 首块后失败
    scripted: list[AIMessage] = []  # 按次序整条返回;非空时优先于 pieces
    binds: list = []  # 每次 bind_tools 收到的工具列表
    seen: list = []  # 每次 _astream 收到的消息快照

    def bind_tools(self, tools, **kwargs):
        self.binds.append(list(tools))
        return self

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _generate(self, messages: list[BaseMessage], *args, **kwargs) -> ChatResult:
        # *args 兼容 langchain-core 1.x ainvoke 经 run_in_executor 的多位置实参
        # (ch05 起意图节点 ainvoke 消费 scripted,此前只有 astream 走 _astream)
        if self.fail_at is not None:
            raise RuntimeError("upstream down" if self.fail_at == 0 else "upstream exploded")
        if self.scripted:
            return ChatResult(generations=[ChatGeneration(message=self.scripted.pop(0))])
        text = "".join(self.pieces)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    async def _astream(self, messages: list[BaseMessage], **kwargs):
        # langchain-core 1.x 契约:_astream 须产出 ChatGenerationChunk(基类取 .message 后往下游发 AIMessageChunk)
        self.seen.append(list(messages))
        if self.scripted:
            msg = self.scripted.pop(0)
            if msg.tool_calls:
                # tool_calls 还原成 tool_call_chunks:让编排层走「chunk 相加聚合出申请单」的真实路径
                yield ChatGenerationChunk(message=AIMessageChunk(
                    content=msg.content or "",
                    tool_call_chunks=[
                        {"name": tc["name"], "args": json.dumps(tc["args"], ensure_ascii=False),
                         "id": tc["id"], "index": i}
                        for i, tc in enumerate(msg.tool_calls)
                    ],
                ))
            else:
                yield ChatGenerationChunk(message=AIMessageChunk(content=msg.content))
            return
        for i, piece in enumerate(self.pieces):
            if self.fail_at is not None and i == self.fail_at:
                raise RuntimeError("upstream exploded")
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
