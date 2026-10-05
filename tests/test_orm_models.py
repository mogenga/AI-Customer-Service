"""ORM 与 sql/ch04.sql DDL 对齐:表名/列名/ENUM 值逐一对上(ch04 起 ORM 先行,灌表靠存量卷手工 DDL)。"""
from sqlalchemy.dialects.mysql import INTEGER

from app.db.models import Base, FaithCaseORM, LowConfidenceQuestionORM


def test_new_tables_registered():
    assert {"low_confidence_questions", "faith_cases"} <= set(Base.metadata.tables)


def test_faith_case_columns_match_ddl():
    cols = {c.name: c for c in FaithCaseORM.__table__.columns}
    assert set(cols) == {"id", "eval_id", "bucket", "query", "strategy", "answer", "reason",
                         "citations", "judge_model", "status", "seen_count",
                         "first_seen_at", "last_seen_at", "resolution", "resolved_at"}
    status = cols["status"].type
    assert list(status.enums) == ["未解决", "已解决", "无需解决"]
    # DDL 权威:seen_count 是 INT UNSIGNED(计划片段写 BIGINT 系笔误),钉死类型防漂移
    assert isinstance(cols["seen_count"].type, INTEGER) and cols["seen_count"].type.unsigned is True


def test_low_confidence_columns_match_ddl():
    cols = {c.name: c for c in LowConfidenceQuestionORM.__table__.columns}
    # original_question 是 ch04 G4 的新增列(检索闸 raw_question 存蒸馏关键词,原话另存此栏)
    assert set(cols) == {"id", "conversation_id", "raw_question", "original_question",
                         "source", "reason", "created_at"}
    assert list(cols["source"].type.enums) == ["retrieval_low_conf", "self_check", "user_feedback"]


def test_indexes_match_ddl():
    """DDL 的 KEY 逐条声明:防 ORM 漏 index=True 静默漂移(auto 索引名不稳定,断列集)。"""
    def key_sets(orm):
        return {tuple(c.name for c in idx.columns) for idx in orm.__table__.indexes}

    # low_confidence_questions:idx_source / idx_created_at
    assert key_sets(LowConfidenceQuestionORM) == {("source",), ("created_at",)}
    # faith_cases:idx_status / idx_last_seen_at(uk_eval_id 是 UniqueConstraint,不在 indexes)
    assert key_sets(FaithCaseORM) == {("status",), ("last_seen_at",)}
