# tests/test_core_infra.py
"""ch07 基础设施三件:唯一 token 估算口径(count_tokens)与 app.log 文件日志(setup_logging)。"""
import logging
import os

from app.core.logsetup import setup_logging
from app.core.tokens import count_tokens


def test_count_tokens_chinese():
    """中文文本计数 > 0,同文本两次调用相等(编码器缓存后口径稳定)。"""
    n1 = count_tokens("订单1001的耳机能退吗")
    n2 = count_tokens("订单1001的耳机能退吗")
    assert n1 > 0
    assert n1 == n2


def test_setup_logging_noop_on_empty(tmp_path):
    """空串 = no-op:不产生文件,root handler 数不变。"""
    target = tmp_path / "app.log"
    before = len(logging.root.handlers)
    setup_logging("")
    assert not target.exists()
    assert len(logging.root.handlers) == before


def test_setup_logging_writes_file(tmp_path):
    """非空路径:子 logger 落一条 INFO 后文件存在且含内容(formatter 带名字与级别);
    二次调用幂等,root handler 数不再增长。结束摘掉 handler 并关文件,保持套件干净。"""
    log_file = tmp_path / "logs" / "app.log"  # 父目录不存在 → 依赖 parents=True 自动建
    before = len(logging.root.handlers)
    root_level_before = logging.root.level
    setup_logging(str(log_file))
    try:
        assert len(logging.root.handlers) == before + 1
        setup_logging(str(log_file))  # 幂等:重复调用不加第二个 handler
        assert len(logging.root.handlers) == before + 1

        logger = logging.getLogger("ch07-core-infra-file-test")
        logger.info("幂等探针写入")
        assert log_file.exists()
        line = log_file.read_text(encoding="utf-8")
        assert "幂等探针写入" in line
        assert "ch07-core-infra-file-test" in line  # %(name)s 生效
        assert "INFO" in line                        # %(levelname)s 生效
    finally:
        for h in list(logging.root.handlers):
            if getattr(h, "baseFilename", None) == os.path.abspath(str(log_file)):
                logging.root.removeHandler(h)
                h.close()
        logging.root.setLevel(root_level_before)
