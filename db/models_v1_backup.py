"""
SQLAlchemy 2.0 ORM models — normalized schema for the Medical AI Chat Assistant.

All 12 tables from the DATABASE_SCHEMA_ANALYSIS.md, fully implemented with:
- Proper foreign keys and ON DELETE policies
- Check constraints for enums
- Relationship back-references for ORM navigation
- JSONB columns where flexible payloads are needed
- Timestamps with timezone awareness
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY as PG_ARRAY, JSONB, UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# ---------------------------------------------------------------------------
# For SQLite compatibility (dev/test), we use plain JSON instead of JSONB
# and VARCHAR(36) instead of PostgreSQL-native UUID.
# ---------------------------------------------------------------------------

try:
    from sqlalchemy.dialects import postgresql
    _HAS_PG = True
except ImportError:
    _HAS_PG = False


def _uuid_default():
    return str(uuid.uuid4())


def _now():
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""
    pass


# ---------------------------------------------------------------------------
# 1. users
# ---------------------------------------------------------------------------


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    external_id: Mapped[Optional[str]] = mapped_column(String(255), unique=True, nullable=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(
        String(50), nullable=False, default="clinician",
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now, onupdate=_now)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", Text, nullable=True, default="{}")

    # Relationships
    sessions: Mapped[list["Session"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    hitl_assignments: Mapped[list["HITLReview"]] = relationship(
        back_populates="assigned_user", foreign_keys="HITLReview.assigned_to"
    )
    rl_reviews: Mapped[list["RLFeedback"]] = relationship(back_populates="reviewer")

    __table_args__ = (
        CheckConstraint(
            "role IN ('clinician', 'physician', 'admin', 'system')",
            name="ck_users_role",
        ),
        Index("idx_users_role_active", "role", postgresql_where=text("is_active = TRUE")),
    )

    def __repr__(self) -> str:
        return f"<User {self.email} role={self.role}>"


# ---------------------------------------------------------------------------
# 2. patients
# ---------------------------------------------------------------------------


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    external_id: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    abha_id: Mapped[Optional[str]] = mapped_column(String(14), unique=True, nullable=True, index=True)
    display_label: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    date_of_birth: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    gender: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", Text, nullable=True, default="{}")

    # Relationships
    sessions: Mapped[list["Session"]] = relationship(back_populates="patient")

    def __repr__(self) -> str:
        return f"<Patient {self.external_id}>"


# ---------------------------------------------------------------------------
# 3. sessions
# ---------------------------------------------------------------------------


class Session(Base):
    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    user_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    patient_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("patients.id", ondelete="SET NULL"), nullable=True
    )
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    last_active_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    message_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", Text, nullable=True, default="{}")

    # Relationships
    user: Mapped[Optional["User"]] = relationship(back_populates="sessions")
    patient: Mapped[Optional["Patient"]] = relationship(back_populates="sessions")
    conversations: Mapped[list["Conversation"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'idle', 'ended', 'expired')",
            name="ck_sessions_status",
        ),
        Index("idx_sessions_user_id", "user_id"),
        Index("idx_sessions_patient_id", "patient_id"),
        Index("idx_sessions_status_active", "status", postgresql_where=text("status = 'active'")),
        Index("idx_sessions_last_active", "last_active_at"),
    )

    def __repr__(self) -> str:
        return f"<Session {self.id[:8]} status={self.status}>"


# ---------------------------------------------------------------------------
# 4. conversations (messages)
# ---------------------------------------------------------------------------


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    trace_id: Mapped[str] = mapped_column(String(36), nullable=False)
    sequence_num: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    raw_query: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    anonymized: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    intent: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", Text, nullable=True, default="{}")

    # Relationships
    session: Mapped["Session"] = relationship(back_populates="conversations")
    pipeline_traces: Mapped[list["PipelineTrace"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )
    hitl_reviews: Mapped[list["HITLReview"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )
    rl_feedbacks: Mapped[list["RLFeedback"]] = relationship(back_populates="conversation")

    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'assistant', 'system')",
            name="ck_conversations_role",
        ),
        Index("idx_conversations_session_seq", "session_id", "sequence_num"),
        Index("idx_conversations_trace_id", "trace_id"),
        Index("idx_conversations_created", "created_at"),
        Index(
            "idx_conversations_low_confidence",
            "confidence", "created_at",
            postgresql_where=text("role = 'assistant' AND confidence < 0.6"),
        ),
    )

    def __repr__(self) -> str:
        return f"<Conversation {self.id[:8]} role={self.role} seq={self.sequence_num}>"


# ---------------------------------------------------------------------------
# 5. pipeline_traces
# ---------------------------------------------------------------------------


class PipelineTrace(Base):
    __tablename__ = "pipeline_traces"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    trace_id: Mapped[str] = mapped_column(String(36), nullable=False)
    node_name: Mapped[str] = mapped_column(String(50), nullable=False)
    node_order: Mapped[int] = mapped_column(Integer, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="completed")
    input_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    output_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", Text, nullable=True, default="{}")

    # Relationships
    conversation: Mapped["Conversation"] = relationship(back_populates="pipeline_traces")

    __table_args__ = (
        CheckConstraint(
            "status IN ('started', 'completed', 'failed', 'skipped')",
            name="ck_traces_status",
        ),
        Index("idx_traces_conversation_id", "conversation_id"),
        Index("idx_traces_trace_id_order", "trace_id", "node_order"),
        Index(
            "idx_traces_status_failed",
            "status",
            postgresql_where=text("status = 'failed'"),
        ),
        Index("idx_traces_started", "started_at"),
    )

    def __repr__(self) -> str:
        return f"<PipelineTrace {self.node_name} status={self.status}>"


# ---------------------------------------------------------------------------
# 6. hitl_reviews
# ---------------------------------------------------------------------------


class HITLReview(Base):
    __tablename__ = "hitl_reviews"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    trace_id: Mapped[str] = mapped_column(String(36), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    assigned_to: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    original_query: Mapped[str] = mapped_column(Text, nullable=False)
    original_response: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    reviewer_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    corrected_response: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", Text, nullable=True, default="{}")

    # Relationships
    conversation: Mapped["Conversation"] = relationship(back_populates="hitl_reviews")
    assigned_user: Mapped[Optional["User"]] = relationship(
        back_populates="hitl_assignments", foreign_keys=[assigned_to]
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'assigned', 'approved', 'rejected', 'expired')",
            name="ck_hitl_status",
        ),
        Index(
            "idx_hitl_status_priority",
            "status", "priority",
            postgresql_where=text("status IN ('pending', 'assigned')"),
        ),
        Index(
            "idx_hitl_assigned",
            "assigned_to",
            postgresql_where=text("assigned_to IS NOT NULL"),
        ),
        Index("idx_hitl_trace", "trace_id"),
        Index("idx_hitl_created", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<HITLReview {self.id[:8]} status={self.status}>"


# ---------------------------------------------------------------------------
# 7. rl_feedback
# ---------------------------------------------------------------------------


class RLFeedback(Base):
    __tablename__ = "rl_feedback"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    conversation_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True
    )
    trace_id: Mapped[str] = mapped_column(String(36), nullable=False)
    reviewer_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    reward: Mapped[float] = mapped_column(Float, nullable=False)
    advantage: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    features: Mapped[Optional[dict]] = mapped_column(Text, nullable=True, default="{}")
    weights_before: Mapped[Optional[dict]] = mapped_column(Text, nullable=True, default="{}")
    weights_after: Mapped[Optional[dict]] = mapped_column(Text, nullable=True, default="{}")
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    # Relationships
    conversation: Mapped[Optional["Conversation"]] = relationship(back_populates="rl_feedbacks")
    reviewer: Mapped[Optional["User"]] = relationship(back_populates="rl_reviews")

    __table_args__ = (
        CheckConstraint("reward >= 0.0 AND reward <= 1.0", name="ck_rl_reward_range"),
        Index("idx_rl_feedback_trace", "trace_id"),
        Index("idx_rl_feedback_created", "created_at"),
        Index("idx_rl_feedback_reviewer", "reviewer_id"),
    )

    def __repr__(self) -> str:
        return f"<RLFeedback {self.id[:8]} reward={self.reward}>"


# ---------------------------------------------------------------------------
# 8. rl_policy_checkpoints
# ---------------------------------------------------------------------------


class RLPolicyCheckpoint(Base):
    __tablename__ = "rl_policy_checkpoints"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    checkpoint_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    weights: Mapped[str] = mapped_column(Text, nullable=False)  # JSON string
    bias: Mapped[float] = mapped_column(Float, nullable=False)
    baseline: Mapped[float] = mapped_column(Float, nullable=False)
    learning_rate: Mapped[float] = mapped_column(Float, nullable=False)
    total_feedback: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    avg_reward: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", Text, nullable=True, default="{}")

    __table_args__ = (
        Index(
            "idx_rl_active_policy",
            "is_active",
            unique=True,
            postgresql_where=text("is_active = TRUE"),
        ),
        Index("idx_rl_checkpoints_created", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<RLPolicyCheckpoint {self.checkpoint_name} active={self.is_active}>"


# ---------------------------------------------------------------------------
# 9. ontology_cache
# ---------------------------------------------------------------------------


class OntologyCache(Base):
    __tablename__ = "ontology_cache"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    source_system: Mapped[str] = mapped_column(String(20), nullable=False)
    source_code: Mapped[str] = mapped_column(String(50), nullable=False)
    target_system: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    target_code: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    mapping_type: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    source: Mapped[str] = mapped_column(String(50), nullable=False, default="mimic")
    valid_from: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    valid_to: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    __table_args__ = (
        CheckConstraint(
            "source_system IN ('icd10', 'snomed_ct', 'loinc', 'rxnorm')",
            name="ck_ontology_source_system",
        ),
        UniqueConstraint(
            "source_system", "source_code", "target_system", "target_code",
            name="uq_ontology_source_target",
        ),
        Index("idx_ontology_source", "source_system", "source_code"),
    )

    def __repr__(self) -> str:
        return f"<OntologyCache {self.source_system}:{self.source_code}>"


# ---------------------------------------------------------------------------
# 10. mcp_call_log
# ---------------------------------------------------------------------------


class MCPCallLog(Base):
    __tablename__ = "mcp_call_log"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    trace_id: Mapped[str] = mapped_column(String(36), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(100), nullable=False)
    parameters: Mapped[Optional[str]] = mapped_column(Text, nullable=True, default="{}")
    response: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="success")
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    __table_args__ = (
        CheckConstraint(
            "status IN ('success', 'error', 'timeout')",
            name="ck_mcp_status",
        ),
        Index("idx_mcp_log_trace", "trace_id"),
        Index("idx_mcp_log_tool", "tool_name", "created_at"),
        Index(
            "idx_mcp_log_errors",
            "status",
            postgresql_where=text("status != 'success'"),
        ),
    )

    def __repr__(self) -> str:
        return f"<MCPCallLog {self.tool_name} status={self.status}>"


# ---------------------------------------------------------------------------
# 11. guardrail_events
# ---------------------------------------------------------------------------


class GuardrailEvent(Base):
    __tablename__ = "guardrail_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    trace_id: Mapped[str] = mapped_column(String(36), nullable=False)
    guardrail_type: Mapped[str] = mapped_column(String(20), nullable=False)
    action: Mapped[str] = mapped_column(String(20), nullable=False)
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    original_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    redacted_fields: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON array
    phi_detected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    __table_args__ = (
        CheckConstraint(
            "guardrail_type IN ('input', 'output')",
            name="ck_guardrail_type",
        ),
        CheckConstraint(
            "action IN ('pass', 'block', 'redact', 'flag')",
            name="ck_guardrail_action",
        ),
        Index("idx_guardrail_trace", "trace_id"),
        Index(
            "idx_guardrail_action_created",
            "action", "created_at",
            postgresql_where=text("action IN ('block', 'flag')"),
        ),
    )

    def __repr__(self) -> str:
        return f"<GuardrailEvent {self.guardrail_type} action={self.action}>"


# ---------------------------------------------------------------------------
# 12. working_memory_kv (PostgreSQL fallback for Redis)
# ---------------------------------------------------------------------------


class WorkingMemoryKV(Base):
    __tablename__ = "working_memory_kv"

    agent_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    key: Mapped[str] = mapped_column(String(500), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    ttl_seconds: Mapped[int] = mapped_column(Integer, nullable=False, default=600)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        Index("idx_wm_expires", "expires_at"),
    )

    def __repr__(self) -> str:
        return f"<WorkingMemoryKV {self.agent_id}:{self.key[:30]}>"


# ---------------------------------------------------------------------------
# 13. system_config
# ---------------------------------------------------------------------------


class SystemConfig(Base):
    __tablename__ = "system_config"

    key: Mapped[str] = mapped_column(String(200), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_by: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id"), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    def __repr__(self) -> str:
        return f"<SystemConfig {self.key}>"
