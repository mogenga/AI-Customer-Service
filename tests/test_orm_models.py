"""ORM 与 sql/ch04.sql、sql/ch07-ddl.sql、sql/ch07-layers.sql DDL 对齐:表名/列名/约束名逐一对上。"""
from sqlalchemy import Text, UniqueConstraint
from sqlalchemy.dialects.mysql import BIGINT, INTEGER

from app.db.models import (
    Base,
    ConversationORM,
    ConversationSummaryORM,
    FaithCaseORM,
    LowConfidenceQuestionORM,
)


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
    # original_question 是 ch04 G4 的新增列(检索闸 raw_question 存蒸馏关键词,原话另存此栏);
    # retrieved_chunks / matched_review_id 是 ch09 飞轮两列
    assert set(cols) == {"id", "conversation_id", "raw_question", "original_question",
                         "source", "reason", "retrieved_chunks", "matched_review_id",
                         "created_at"}
    assert list(cols["source"].type.enums) == ["retrieval_low_conf", "self_check", "user_feedback"]
    # retrieved_chunks 必须 none_as_null:没走检索为 SQL NULL,不是 JSON 'null'
    assert cols["retrieved_chunks"].type.none_as_null is True


def test_indexes_match_ddl():
    """DDL 的 KEY 逐条声明:防 ORM 漏 index=True 静默漂移(auto 索引名不稳定,断列集)。"""
    def key_sets(orm):
        return {tuple(c.name for c in idx.columns) for idx in orm.__table__.indexes}

    # low_confidence_questions:idx_source / idx_created_at / ch09 的 idx_matched_review_id
    assert key_sets(LowConfidenceQuestionORM) == {("source",), ("created_at",), ("matched_review_id",)}
    # faith_cases:idx_status / idx_last_seen_at(uk_eval_id 是 UniqueConstraint,不在 indexes)
    assert key_sets(FaithCaseORM) == {("status",), ("last_seen_at",)}


def test_conversation_new_columns():
    """ch07 三列可空:summary 投影(Text)+ 两个锚点(BIGINT UNSIGNED)。

    可空是 DDL 语义:老会话行没摘要没锚点,分层全部退化为层 1 原文。
    """
    cols = {c.name: c for c in ConversationORM.__table__.columns}
    assert isinstance(cols["summary"].type, Text) and cols["summary"].nullable is True
    for name in ("summary_upto_msg_id", "layer1_from_msg_id"):
        col = cols[name]
        assert isinstance(col.type, BIGINT) and col.type.unsigned is True
        assert col.nullable is True


def test_conversation_summary_orm_columns():
    """conversation_summaries:表名/列名/约束名逐字对齐 ch07-layers.sql,防 ORM 静默漂移。"""
    assert ConversationSummaryORM.__tablename__ == "conversation_summaries"
    cols = {c.name: c for c in ConversationSummaryORM.__table__.columns}
    assert set(cols) == {"id", "conversation_id", "seq", "from_msg_id", "upto_msg_id",
                         "content", "created_at"}
    # DDL 权威:seq 是 INT(有符号),其余 id 列是 BIGINT UNSIGNED
    assert isinstance(cols["seq"].type, INTEGER) and cols["seq"].type.unsigned is False
    for name in ("id", "conversation_id", "from_msg_id", "upto_msg_id"):
        col = cols[name]
        assert isinstance(col.type, BIGINT) and col.type.unsigned is True
    # uk_conv_seq(conversation_id, seq):一段一行只追加的唯一性所在
    uks = [c for c in ConversationSummaryORM.__table__.constraints if isinstance(c, UniqueConstraint)]
    assert len(uks) == 1 and uks[0].name == "uk_conv_seq"
    assert tuple(c.name for c in uks[0].columns) == ("conversation_id", "seq")
    # idx_conv_upto(conversation_id, upto_msg_id):按会话拉全部段落拼投影的路径
    idx = {i.name: tuple(c.name for c in i.columns) for i in ConversationSummaryORM.__table__.indexes}
    assert idx == {"idx_conv_upto": ("conversation_id", "upto_msg_id")}


def test_tool_audit_log_orm_columns():
    from app.db.models import ToolAuditLogORM
    cols = set(ToolAuditLogORM.__table__.columns.keys())
    assert cols == {"id", "conversation_id", "tool_call_id", "tool_name", "tool_source",
                    "mcp_server", "arguments", "result_summary", "status", "error_message",
                    "retry_count", "duration_ms", "created_at"}
    # ch08.sql 权威:两个 ENUM 的中文/英文落值逐字对齐
    by_name = {c.name: c for c in ToolAuditLogORM.__table__.columns}
    assert list(by_name["tool_source"].type.enums) == ["builtin", "mcp"]
    assert list(by_name["status"].type.enums) == ["成功", "失败", "超时", "校验拦下", "权限拒绝"]
    # 整数列 UNSIGNED(DDL 全部声明),防 ORM 漂移成有符号
    for name in ("id", "conversation_id", "retry_count", "duration_ms"):
        assert by_name[name].type.unsigned is True, name
    # arguments 必须 none_as_null:None 落 SQL NULL 而非 JSON 'null'(同 FaithCaseORM.citations)
    assert by_name["arguments"].type.none_as_null is True
    # 三个 KEY 逐列对齐(uk 之类不在 indexes;auto 索引名不稳,断列集同 test_indexes_match_ddl)
    assert {tuple(c.name for c in idx.columns) for idx in ToolAuditLogORM.__table__.indexes} == {
        ("conversation_id",), ("tool_name",), ("status",)}


def test_ch09_review_queue_and_eval_run_orm_columns():
    """ch09.sql 权威:两表列集、中文 ENUM 落值、UNSIGNED 与 KEY 逐一对上。"""
    from app.db.models import EvalRunORM, ReviewQueueORM

    review = {c.name: c for c in ReviewQueueORM.__table__.columns}
    assert ReviewQueueORM.__tablename__ == "review_queue"
    assert set(review) == {"id", "normalized_question", "ai_suggested_answer",
                           "occurrence_count", "review_status", "approved_answer",
                           "created_at", "updated_at"}
    assert list(review["review_status"].type.enums) == ["待审", "通过", "驳回"]
    for name in ("id", "occurrence_count"):
        assert review[name].type.unsigned is True, name
    assert {tuple(c.name for c in idx.columns) for idx in ReviewQueueORM.__table__.indexes} == {
        ("review_status",)}

    run = {c.name: c for c in EvalRunORM.__table__.columns}
    assert EvalRunORM.__tablename__ == "eval_runs"
    assert set(run) == {"id", "triggered_by", "dataset_size", "metrics", "created_at"}
    assert list(run["triggered_by"].type.enums) == ["定时", "手动"]
    assert run["id"].type.unsigned is True and run["dataset_size"].type.unsigned is True
    assert run["metrics"].nullable is False            # DDL NOT NULL:每轮必须带指标
    assert {tuple(c.name for c in idx.columns) for idx in EvalRunORM.__table__.indexes} == {
        ("created_at",)}


def test_topic_classification_columns_match_ddl():
    """sql/topics.sql 权威:列集、question_id 唯一(uk_question_id:同一个问题只归一次类)。"""
    from app.db.models import TopicClassificationORM

    assert TopicClassificationORM.__tablename__ == "topic_classifications"
    cols = {c.name: c for c in TopicClassificationORM.__table__.columns}
    assert set(cols) == {"id", "question_id", "labels", "classified_at"}
    assert cols["question_id"].unique is True
    assert cols["id"].type.unsigned is True and cols["question_id"].type.unsigned is True
    assert cols["labels"].nullable is False and cols["classified_at"].nullable is False
