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


def test_parse_bare_array_with_bracket_inside_answer():
    # 答案文本里的 [编号] 在 JSON 字符串内,不得干扰解析(锁住嵌套方括号的正确行为)
    text = '[{"question": "q1", "answer": "见[编号1]说明"}]'
    assert parse_qa_pairs(text) == [{"question": "q1", "answer": "见[编号1]说明"}]


def test_parse_prose_prefix_with_bracket():
    # 前缀散文自带方括号(非 JSON)→ 扫描解析失败自动跳过,取后面真数组
    text = '说明[见下]\n[{"question": "q", "answer": "a"}]'
    assert parse_qa_pairs(text) == [{"question": "q", "answer": "a"}]


def test_parse_multiple_arrays_takes_first():
    text = '[{"question": "q1", "answer": "a1"}] 中间文字 [{"question": "q2", "answer": "a2"}]'
    assert parse_qa_pairs(text) == [{"question": "q1", "answer": "a1"}]


def test_parse_fenced_invalid_falls_back_to_scan():
    # 围栏命中但内容 loads 失败(捕获到两段数组夹杂讯)→ 回落扫描取第一个合法数组
    text = '```json\n[{"question": "q1", "answer": "a1"}] 杂讯 [{"question": "q2", "answer": "a2"}]\n```'
    assert parse_qa_pairs(text) == [{"question": "q1", "answer": "a1"}]


def test_parse_drops_null_and_numeric_fields():
    # str(None)="None"/str(123)="123" 不得混进结果(字段必须是真字符串)
    text = json.dumps([
        {"question": None, "answer": "a1"},
        {"question": 123, "answer": "a2"},
        {"question": "q3", "answer": None},
        {"question": "q4", "answer": "a4"},
    ])
    assert parse_qa_pairs(text) == [{"question": "q4", "answer": "a4"}]
