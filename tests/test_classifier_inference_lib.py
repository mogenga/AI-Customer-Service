# tests/test_classifier_inference_lib.py
"""推理纯函数:阈值应用与空标签兜底(无网络、无 DB、无 torch)。"""
import numpy as np

from scripts.classifier.inference_lib import apply_threshold

def test_threshold_marks_all_above():
    probs = np.array([[0.9, 0.2, 0.8], [0.1, 0.1, 0.1]])
    out = apply_threshold(probs, 0.5)
    assert out[0].tolist() == [1, 0, 1]
    # 第二行全不过线 → argmax 兜底置 1,不产出空标签
    assert out[1].tolist() == [1, 0, 0]

def test_threshold_is_inclusive():
    # 边界值必须命中:第二列入界,整行非空、不触发兜底。
    # 若实现误用 `>`,本行会是 [0, 1](非空、无兜底),与 [1, 1] 不等——可鉴别。
    probs = np.array([[0.5, 0.6]])
    assert apply_threshold(probs, 0.5).tolist() == [[1, 1]]

def test_empty_row_falls_back_to_argmax():
    probs = np.array([[0.1, 0.4, 0.3]])
    assert apply_threshold(probs, 0.5).tolist() == [[0, 1, 0]]

def test_empty_input():
    assert apply_threshold(np.zeros((0, 3)), 0.5).shape == (0, 3)
