"""抽取链 JSON 解析纯函数:容忍 ```json 围栏/前后噪音/非法行。"""
import json

from app.knowledge.qa_extract import parse_qa_pairs


def test_parse_plain_array():
    out = parse_qa_pairs('[{"question": "q1", "answer": "a1"}]')
    assert out == [{"question": "q1", "answer": "a1"}]


def test_parse_fenced_and_prose():
    text = '抽取结果如下:\n```json\n[{"question": "q", "answer": "a"}]\n```\n以上。'
    assert parse_qa_pairs(text) == [{"question": "q", "answer": "a"}]


def test_parse_drops_invalid_entries():
    text = json.dumps([
        {"question": "q1", "answer": "a1"},
        {"question": "", "answer": "a2"},          # 空问法丢弃
        {"question": "q3"},                        # 缺答案丢弃
        "不是字典",                                 # 非法行丢弃
    ], ensure_ascii=False)
    out = parse_qa_pairs(text)
    assert out == [{"question": "q1", "answer": "a1"}]


def test_parse_total_garbage_returns_empty():
    assert parse_qa_pairs("模型抽风输出") == []
