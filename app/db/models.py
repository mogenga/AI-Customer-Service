# app/db/models.py
"""十三个 ORM,严格对齐 sql/ch02.sql、sql/ch03.sql、sql/ch04.sql、sql/ch07-ddl.sql、sql/ch07-layers.sql、sql/ch08.sql、sql/ch09.sql、sql/ch10.sql 的 DDL;改表先改 DDL 再改这里。"""
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.mysql import BIGINT, ENUM, INTEGER, JSON, TINYINT
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class ConversationORM(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(ENUM("进行中", "已转人工", "已结束"), default="进行中")
    # ── ch07:分层上下文(ch07-ddl.sql 两列 + ch07-layers.sql 一列)──
    # 锚点只表达边界不搬数据:id ≤ summary_upto 已进梗概,其后到 layer1_from 为层 2 半压,再后为层 1 原文
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)  # 最近几段梗概拼成的投影,每次追加段落重建
    summary_upto_msg_id: Mapped[int | None] = mapped_column(BIGINT(unsigned=True), nullable=True)  # 摘要已覆盖到哪条
    layer1_from_msg_id: Mapped[int | None] = mapped_column(BIGINT(unsigned=True), nullable=True)  # 层1(原文)起点
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())


class ConversationSummaryORM(Base):
    """分段摘要,一段一行只追加;压完的段落不再回炉重压(D5)。"""

    __tablename__ = "conversation_summaries"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(BIGINT(unsigned=True))  # DDL 未声明外键,ORM 同样不加
    seq: Mapped[int] = mapped_column(INTEGER)  # 第几段,从 1 开始
    from_msg_id: Mapped[int] = mapped_column(BIGINT(unsigned=True))  # 这段覆盖的消息区间,闭区间
    upto_msg_id: Mapped[int] = mapped_column(BIGINT(unsigned=True))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("conversation_id", "seq", name="uk_conv_seq"),
        Index("idx_conv_upto", "conversation_id", "upto_msg_id"),
    )


class MessageORM(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        BIGINT(unsigned=True), ForeignKey("conversations.id"), index=True
    )
    role: Mapped[str] = mapped_column(ENUM("user", "assistant", "tool"))
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    tool_calls: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [{id,name,args}]
    tool_call_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class FaqORM(Base):
    __tablename__ = "faq"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    question: Mapped[str] = mapped_column(String(512))
    answer: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())


class TicketORM(Base):
    __tablename__ = "tickets"

    ticket_no: Mapped[str] = mapped_column(String(32), primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        BIGINT(unsigned=True), ForeignKey("conversations.id"), index=True
    )
    description: Mapped[str] = mapped_column(Text)
    ticket_type: Mapped[str] = mapped_column(ENUM("售后", "投诉", "咨询"))
    status: Mapped[str] = mapped_column(ENUM("待处理", "已处理"), default="待处理")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class KnowledgeChunkORM(Base):
    __tablename__ = "knowledge_chunks"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    category: Mapped[str] = mapped_column(String(255), index=True)
    questions: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    section_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    content_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    is_key_clause: Mapped[int] = mapped_column(TINYINT(1), nullable=False, default=0)
    prev_chunk_id: Mapped[int | None] = mapped_column(
        BIGINT(unsigned=True), ForeignKey("knowledge_chunks.id", ondelete="SET NULL"), nullable=True
    )
    next_chunk_id: Mapped[int | None] = mapped_column(
        BIGINT(unsigned=True), ForeignKey("knowledge_chunks.id", ondelete="SET NULL"), nullable=True
    )
    vector_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    vectorize_status: Mapped[str] = mapped_column(ENUM("pending", "done"), default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())


class QaStagingORM(Base):
    __tablename__ = "qa_extraction_staging"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    batch_no: Mapped[str] = mapped_column(String(64), index=True)
    source_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(ENUM("extracted", "kept", "discarded"), default="extracted", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class LowConfidenceQuestionORM(Base):
    __tablename__ = "low_confidence_questions"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    conversation_id: Mapped[int | None] = mapped_column(
        BIGINT(unsigned=True), ForeignKey("conversations.id"), nullable=True
    )
    raw_question: Mapped[str] = mapped_column(Text)
    # ch04 G4:检索闸行 raw_question 存的是模型蒸馏出的工具关键词,用户原话另存此栏(补知识要用原话)
    original_question: Mapped[str | None] = mapped_column(Text, nullable=True)
    source: Mapped[str] = mapped_column(ENUM("retrieval_low_conf", "self_check", "user_feedback"), index=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    # ── ch09:飞轮两列 ──
    # none_as_null 同 FaithCaseORM.citations:没走检索的入口 None 落 SQL NULL(而非 JSON 'null'),
    # 审核页与 👎 回捞都按「无快照」处理
    retrieved_chunks: Mapped[list | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    matched_review_id: Mapped[int | None] = mapped_column(
        BIGINT(unsigned=True), ForeignKey("review_queue.id", ondelete="SET NULL"), nullable=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), index=True)


class FaithCaseORM(Base):
    __tablename__ = "faith_cases"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    eval_id: Mapped[str] = mapped_column(String(16), unique=True)
    bucket: Mapped[str] = mapped_column(String(24))
    query: Mapped[str] = mapped_column(String(512))
    strategy: Mapped[str] = mapped_column(String(24), default="hybrid_rerank")
    answer: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)
    # none_as_null 必须传进类型构造:作列关键字会被当方言参数静默吞掉(SAWarning 也只提示不报错)。
    # 置 True → None 落 SQL NULL(而不是 JSON 'null' 字面量),对齐 DDL「老数据没记为 NULL」的 IS NULL 语义
    citations: Mapped[list | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    judge_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(ENUM("未解决", "已解决", "无需解决"), default="未解决", index=True)
    seen_count: Mapped[int] = mapped_column(INTEGER(unsigned=True), default=1)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), index=True)
    resolution: Mapped[str | None] = mapped_column(String(300), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class ToolAuditLogORM(Base):
    """工具调用审计,统一执行引擎每次调用落一条(ch08.sql:不挂外键,审计写入不能被引用约束拦住)。"""

    __tablename__ = "tool_audit_logs"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    conversation_id: Mapped[int | None] = mapped_column(BIGINT(unsigned=True), nullable=True, index=True)
    tool_call_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tool_name: Mapped[str] = mapped_column(String(128), index=True)
    tool_source: Mapped[str] = mapped_column(ENUM("builtin", "mcp"))
    mcp_server: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # none_as_null 同 FaithCaseORM.citations:None 落 SQL NULL 而非 JSON 'null' 字面量(审计无参数时须可 IS NULL)
    arguments: Mapped[dict | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    result_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(ENUM("成功", "失败", "超时", "校验拦下", "权限拒绝"), index=True)
    error_message: Mapped[str | None] = mapped_column(String(512), nullable=True)
    retry_count: Mapped[int] = mapped_column(TINYINT(unsigned=True), default=0)  # 写操作默认不重试恒为 0
    duration_ms: Mapped[int | None] = mapped_column(INTEGER(unsigned=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ReviewQueueORM(Base):
    """ch09 飞轮待审队列:一行 = 一个去重后的知识缺口,查重命中只累加 occurrence_count(驳回即终审不复活)。"""

    __tablename__ = "review_queue"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    normalized_question: Mapped[str] = mapped_column(String(512))
    ai_suggested_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    occurrence_count: Mapped[int] = mapped_column(INTEGER(unsigned=True), default=1)
    review_status: Mapped[str] = mapped_column(
        ENUM("待审", "通过", "驳回"), default="待审", index=True
    )
    approved_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class EvalRunORM(Base):
    """ch09 评估轮次:一行 = 流水线跑完的一轮,metrics 按时间连起来就是趋势线。"""

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    triggered_by: Mapped[str] = mapped_column(ENUM("定时", "手动"), default="定时")
    dataset_size: Mapped[int] = mapped_column(INTEGER(unsigned=True))
    metrics: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), index=True)


class TopicClassificationORM(Base):
    """ch10 归类结果:一行 = 池里一个问题的一次归类,question_id 唯一即不重复归类。"""

    __tablename__ = "topic_classifications"

    id: Mapped[int] = mapped_column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    question_id: Mapped[int] = mapped_column(
        BIGINT(unsigned=True), ForeignKey("low_confidence_questions.id"), unique=True)
    labels: Mapped[list] = mapped_column(JSON)
    classified_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
