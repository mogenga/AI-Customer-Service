# tests/test_prompts.py
from langchain_core.messages import HumanMessage

from app.prompts.chat import build_chat_prompt
from app.prompts.extraction import build_extraction_prompt


def test_chat_prompt_structure_and_variables():
    prompt = build_chat_prompt()
    msgs = prompt.invoke(
        {"history": [HumanMessage(content="之前的消息")], "input": "新问题"}
    ).to_messages()
    assert msgs[0].type == "system" and "电商智能客服" in msgs[0].content
    assert msgs[1].content == "之前的消息"
    assert msgs[-1].type == "human" and msgs[-1].content == "新问题"


def test_extraction_prompt_formats_without_placeholder_error():
    prompt = build_extraction_prompt()
    out = prompt.invoke({"text": "我要退款"}).to_messages()
    assert len(out) == 1
    assert "我要退款" in out[0].content
    assert "退款、退货退款、换货" in out[0].content  # 枚举值在模板里


def test_prompt_covers_all_issue_types():
    from app.services.schemas import IssueType
    prompt = build_extraction_prompt()
    out = prompt.invoke({"text": "x"}).to_messages()[0].content
    for member in IssueType:
        assert member.value in out  # 枚举值与模板永不漂移


def test_extraction_prompt_has_no_brace_residue():
    prompt = build_extraction_prompt()
    out = prompt.invoke({"text": "我要退款"}).to_messages()
    assert "{{" not in out[0].content and "}}" not in out[0].content
