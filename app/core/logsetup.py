# app/core/logsetup.py
"""app.log 文件日志装配:root logger 挂轮转文件 handler,全章唯一入口(main 首行调用)。

- 空串 no-op:log_file 默认 "",单测只走 stdout 不落盘
- 非空:RotatingFileHandler(10MB × 5 份,utf-8),handler 与 root 同升到 INFO,
  格式 `%(asctime)s %(levelname)s %(name)s: %(message)s`;父目录不存在则自动创建
- 幂等:挂前按「handler 类 + 目标文件路径」判重,重复调用不加第二个 handler
"""
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(log_file: str) -> None:
    """log_file 非空时给 root logger 挂一个轮转文件 handler(level INFO);空串直接返回。"""
    if not log_file:
        return
    # baseFilename 是 logging 内部对入参做的 os.path.abspath,判重用同一口径才对得上
    target_abspath = os.path.abspath(log_file)
    for h in logging.root.handlers:
        if isinstance(h, RotatingFileHandler) and h.baseFilename == target_abspath:
            return

    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(log_file, maxBytes=10_000_000, backupCount=5, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter(_FORMAT))
    logging.root.addHandler(handler)
    logging.root.setLevel(logging.INFO)  # 默认 WARNING 会把 root 上的直接 INFO 记录挡在 handler 之前
