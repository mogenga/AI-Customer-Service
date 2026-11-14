# scripts/classifier/inference_lib.py
"""推理纯函数:阈值应用与空标签兜底。

契约:
- `probs` 为 17 个类目各自独立的 sigmoid 概率矩阵,形状 `(n, k)`,
  `k = 17`(与 `app/core/taxonomy.py` 的类目数一致);
- 元素 `>= threshold` 置 1,否则置 0(边界值算过线);
- 某行全 0(没有任何类目过线)时,把该行 argmax(最高分)位置 1 兜底,
  保证任何一条输入都不会产出空标签集;同分时 `argmax` 取首个;
- 空输入 `(0, k)` 返回形状 `(0, k)` 的空矩阵,不特判也不报错。

`evaluate`(离线评测)与 `serve`(在线 ONNX 推理)共用这一个函数,
不在各自流程里复制阈值/兜底逻辑——行为只有一个来源,不会分叉。
本模块只依赖 numpy:serve 的轻运行时(不装 torch/transformers)也能 import。
"""
import numpy as np

def apply_threshold(probs: np.ndarray, threshold: float) -> np.ndarray:
    """按阈值把概率矩阵二值化,全 0 行取 argmax 兜底置 1,返回同形状 int 矩阵。"""
    out = (probs >= threshold).astype(int)
    empty_rows = ~out.any(axis=1)
    out[empty_rows, probs[empty_rows].argmax(axis=1)] = 1
    return out
