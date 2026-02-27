"""
SQLAlchemy 2.0 ORM models — fully normalized schema for the Medical AI Chat Assistant.

28 tables across 6 domains, designed for 10K+ DAU:

  IDENTITY (6):  users, user_api_keys, user_auth_tokens,
                 patients, patient_consents, patient_health_records
  CLINICAL (4):  sessions, conversations, conversation_attachments,
                 wearable_readings
  PIPELINE (6):  pipeline_traces, explainability_reports,
                 clinical_recommendations, context_analyses,
                 knowledge_gaps, knowledge_gap_occurrences
  REVIEW   (3):  hitl_reviews, rl_feedback, rl_policy_checkpoints
  DATA     (4):  ontology_cache, mcp_call_log, guardrail_events, audit_log
  INFRA    (3):  working_memory_kv, system_config, ehr_connections

Key design decisions:
  - String(36) UUIDs for SQLite dev compatibility; native UUID for Postgres prod
  - JSONB-alike via Text (portable) with explicit columns for queryable fields
  - Partial indexes with postgresql_where for hot-path queries
  - Composite indexes aligned with actual query patterns
  - Soft-delete (is_deleted) on Patient for regulatory retention
  - Immutable append-only tables for audit/compliance (patient_consents, audit_log)
  - No cascading hard-deletes on clinical data — SET NULL or RESTRICT
  - Write-amplification reduction: removed message_count increment on Session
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
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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


# ═══════════════════════════════════════════════════════════════════════════
# DOMAIN 1 — IDENTITY  (6 tables)
# ═══════════════════════════════════════════════════════════════════════════


# ---------------------------------------------------------------------------
# 1. users
# ---------------------------------------------------------------------------


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    external_id: Mapped[Optional[str]] = mapped_column(String(255), unique=True, nullable=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(255), nullable=False)
    password_hash: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    role: Mapped[str] = mapped_column(
        String(50), nullable=False, default="clinician",
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    mfa_secret: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    failed_login_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    locked_until: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now, onupdate=_now)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", Text, nullable=True, default="{}")

    # Relationships
    sessions: Mapped[list["Session"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    api_keys: Mapped[list["UserAPIKey"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    auth_tokens: Mapped[list["UserAuthToken"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    hitl_assignments: Mapped[list["HITLReview"]] = relationship(
        back_populates="assigned_user", foreign_keys="HITLReview.assigned_to"
    )
    rl_reviews: Mapped[list["RLFeedback"]] = relationship(back_populates="reviewer")
    audit_logs: Mapped[list["AuditLog"]] = relationship(back_populates="user")

    __table_args__ = (
        CheckConstraint(
            "role IN ('clinician', 'physician', 'admin', 'system')",
            name="ck_users_role",
        ),
        Index("idx_users_role_active", "role", postgresql_where=text("is_active = TRUE")),
        Index("idx_users_email", "email"),
    )

    def __repr__(self) -> str:
        return f"<User {self.email} role={self.role}>"


# ---------------------------------------------------------------------------
# 2. user_api_keys
# ---------------------------------------------------------------------------


class UserAPIKey(Base):
    """
    Separate table for API keys — one user can have multiple keys
    with independent revocation and expiry.  Key stored as SHA-256 hash.
    """
    __tablename__ = "user_api_keys"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(8), nullable=False)
    label: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    scopes: Mapped[Optional[str]] = mapped_column(Text, nullable=True, default="[]")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    # Relationships
    user: Mapped["User"] = relationship(back_populates="api_keys")

    __table_args__ = (
        Index("idx_api_keys_hash", "key_hash"),
        Index("idx_api_keys_user", "user_id"),
        Index(
            "idx_api_keys_active",
            "is_active",
            postgresql_where=text("is_active = TRUE"),
        ),
    )

    def __repr__(self) -> str:
        return f"<UserAPIKey {self.key_prefix}… user={self.user_id[:8]}>"


# ---------------------------------------------------------------------------
# 3. user_auth_tokens (refresh tokens — access tokens stay stateless)
# ---------------------------------------------------------------------------


class UserAuthToken(Base):
    """
    Stores refresh tokens + session binding.  Access tokens are stateless
    JWTs validated by signature only — never stored.
    """
    __tablename__ = "user_auth_tokens"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    device_fingerprint: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    ip_address: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    is_revoked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    issued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Relationships
    user: Mapped["User"] = relationship(back_populates="auth_tokens")

    __table_args__ = (
        Index("idx_auth_tokens_hash", "token_hash"),
        Index("idx_auth_tokens_user", "user_id"),
        Index(
            "idx_auth_tokens_cleanup",
            "expires_at",
            postgresql_where=text("is_revoked = FALSE"),
        ),
    )

    def __repr__(self) -> str:
        return f"<UserAuthToken user={self.user_id[:8]} revoked={self.is_revoked}>"


# ---------------------------------------------------------------------------
# 4. patients
# ---------------------------------------------------------------------------


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    external_id: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    abha_id: Mapped[Optional[str]] = mapped_column(String(19), unique=True, nullable=True)  # XX-XXXX-XXXX-XXXX
    display_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    date_of_birth: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    gender: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    phone_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    email_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    address_district: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    blood_group: Mapped[Optional[str]] = mapped_column(String(5), nullable=True)
    emergency_contact_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    is_deleted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now, onupdate=_now)
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", Text, nullable=True, default="{}")

    # Relationships
    sessions: Mapped[list["Session"]] = relationship(back_populates="patient")
    consents: Mapped[list["PatientConsent"]] = relationship(back_populates="patient", cascade="all, delete-orphan")
    health_records: Mapped[list["PatientHealthRecord"]] = relationship(back_populates="patient", cascade="all, delete-orphan")
    wearable_readings: Mapped[list["WearableReading"]] = relationship(back_populates="patient", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_patients_abha", "abha_id", postgresql_where=text("abha_id IS NOT NULL")),
        Index("idx_patients_external", "external_id"),
        Index("idx_patients_dob_gender", "date_of_birth", "gender"),
        Index(
            "idx_patients_active",
            "is_deleted",
            postgresql_where=text("is_deleted = FALSE"),
        ),
    )

    def __repr__(self) -> str:
        return f"<Patient {self.external_id} abha={self.abha_id}>"


# ---------------------------------------------------------------------------
# 5. patient_consents
# ---------------------------------------------------------------------------


class PatientConsent(Base):
    """
    Immutable append-only consent ledger.  Every grant/revoke is a new row.
    Current consent status = latest row per (patient_id, consent_type).
    """
    __tablename__ = "patient_consents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    patient_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patients.id", ondelete="RESTRICT"), nullable=False
    )
    consent_type: Mapped[str] = mapped_column(String(50), nullable=False)
    action: Mapped[str] = mapped_column(String(10), nullable=False)
    purpose: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    granted_to: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    ip_address: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", Text, nullable=True, default="{}")

    # Relationships
    patient: Mapped["Patient"] = relationship(back_populates="consents")

    __table_args__ = (
        CheckConstraint(
            "action IN ('grant', 'revoke')",
            name="ck_consent_action",
        ),
        CheckConstraint(
            "consent_type IN ('data_sharing', 'treatment', 'research', 'ai_processing', 'ehr_access', 'wearable_collection', 'general')",
            name="ck_consent_type",
        ),
        Index("idx_consents_patient_type", "patient_id", "consent_type", "created_at"),
        Index("idx_consents_created", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<PatientConsent {self.consent_type} {self.action}>"


# ---------------------------------------------------------------------------
# 6. patient_health_records
# ---------------------------------------------------------------------------


class PatientHealthRecord(Base):
    """
    Structured health records linked to ABHA patients.
    Covers lab results, prescriptions, diagnoses, procedures, imaging.
    """
    __tablename__ = "patient_health_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    patient_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patients.id", ondelete="RESTRICT"), nullable=False
    )
    record_type: Mapped[str] = mapped_column(String(30), nullable=False)
    source_system: Mapped[str] = mapped_column(String(50), nullable=False, default="manual")
    source_record_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    coded_diagnosis: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    data: Mapped[Optional[str]] = mapped_column(Text, nullable=True, default="{}")
    effective_date: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    provider_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    is_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", Text, nullable=True, default="{}")

    # Relationships
    patient: Mapped["Patient"] = relationship(back_populates="health_records")

    __table_args__ = (
        CheckConstraint(
            "record_type IN ('lab_result', 'prescription', 'diagnosis', 'procedure', 'imaging', 'discharge_summary', 'clinical_note', 'vaccination', 'vitals', 'other')",
            name="ck_health_record_type",
        ),
        Index("idx_health_records_patient", "patient_id", "record_type", "effective_date"),
        Index("idx_health_records_source", "source_system", "source_record_id"),
        Index("idx_health_records_diagnosis", "coded_diagnosis", postgresql_where=text("coded_diagnosis IS NOT NULL")),
        Index("idx_health_records_effective", "effective_date"),
    )

    def __repr__(self) -> str:
        return f"<PatientHealthRecord {self.record_type} patient={self.patient_id[:8]}>"


# ═══════════════════════════════════════════════════════════════════════════
# DOMAIN 2 — CLINICAL SESSIONS  (4 tables)
# ═══════════════════════════════════════════════════════════════════════════


# ---------------------------------------------------------------------------
# 7. sessions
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
    client_type: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    client_version: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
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
# 8. conversations (messages)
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
    response_time_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    model_used: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    metadata_: Mapped[Optional[dict]] = mapped_column("metadata", Text, nullable=True, default="{}")

    # Relationships
    session: Mapped["Session"] = relationship(back_populates="conversations")
    attachments: Mapped[list["ConversationAttachment"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )
    pipeline_traces: Mapped[list["PipelineTrace"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )
    explainability_report: Mapped[Optional["ExplainabilityReport"]] = relationship(
        back_populates="conversation", uselist=False, cascade="all, delete-orphan"
    )
    recommendations: Mapped[list["ClinicalRecommendation"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )
    context_analysis: Mapped[Optional["ContextAnalysis"]] = relationship(
        back_populates="conversation", uselist=False, cascade="all, delete-orphan"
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
        Index("idx_conversations_model", "model_used", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<Conversation {self.id[:8]} role={self.role} seq={self.sequence_num}>"


# ---------------------------------------------------------------------------
# 9. conversation_attachments
# ---------------------------------------------------------------------------


class ConversationAttachment(Base):
    """
    File uploads (images, audio, wearable CSVs) linked to a conversation message.
    Binary content stored on disk/S3 — DB holds metadata only.
    """
    __tablename__ = "conversation_attachments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    file_type: Mapped[str] = mapped_column(String(20), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(100), nullable=False)
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    storage_path: Mapped[str] = mapped_column(String(500), nullable=False)
    checksum_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    processing_status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    processing_result: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    # Relationships
    conversation: Mapped["Conversation"] = relationship(back_populates="attachments")

    __table_args__ = (
        CheckConstraint(
            "file_type IN ('image', 'audio', 'wearable', 'document', 'other')",
            name="ck_attachment_type",
        ),
        CheckConstraint(
            "processing_status IN ('pending', 'processing', 'completed', 'failed')",
            name="ck_attachment_processing",
        ),
        Index("idx_attachments_conversation", "conversation_id"),
        Index("idx_attachments_type", "file_type", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<ConversationAttachment {self.file_type} {self.file_name}>"


# ---------------------------------------------------------------------------
# 10. wearable_readings
# ---------------------------------------------------------------------------


class WearableReading(Base):
    """
    Individual wearable sensor analysis results (HRV, EDA).
    Raw signal arrays stored in data JSON; extracted metrics in explicit columns
    for efficient querying and alerting.
    """
    __tablename__ = "wearable_readings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    patient_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patients.id", ondelete="RESTRICT"), nullable=False
    )
    reading_type: Mapped[str] = mapped_column(String(20), nullable=False)
    device_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    duration_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # ---- HRV extracted metrics ----
    mean_hr_bpm: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sdnn_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    rmssd_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    pnn50_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    lf_hf_ratio: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # ---- EDA extracted metrics ----
    mean_scl_us: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    scl_std: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    scr_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    stress_index: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # ---- Interpretation ----
    interpretation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    risk_flags: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # ---- Raw data ----
    data: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    # Relationships
    patient: Mapped["Patient"] = relationship(back_populates="wearable_readings")

    __table_args__ = (
        CheckConstraint(
            "reading_type IN ('hrv', 'eda', 'combined')",
            name="ck_wearable_type",
        ),
        Index("idx_wearable_patient_time", "patient_id", "reading_type", "recorded_at"),
        Index("idx_wearable_recorded", "recorded_at"),
        Index(
            "idx_wearable_abnormal_hr",
            "mean_hr_bpm",
            postgresql_where=text("mean_hr_bpm < 50 OR mean_hr_bpm > 120"),
        ),
        Index(
            "idx_wearable_high_stress",
            "stress_index",
            postgresql_where=text("stress_index > 0.7"),
        ),
    )

    def __repr__(self) -> str:
        return f"<WearableReading {self.reading_type} patient={self.patient_id[:8]}>"


# ═══════════════════════════════════════════════════════════════════════════
# DOMAIN 3 — PIPELINE & AI ANALYSIS  (6 tables)
# ═══════════════════════════════════════════════════════════════════════════


# ---------------------------------------------------------------------------
# 11. pipeline_traces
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
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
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
        Index("idx_traces_duration", "node_name", "duration_ms"),
    )

    def __repr__(self) -> str:
        return f"<PipelineTrace {self.node_name} status={self.status}>"


# ---------------------------------------------------------------------------
# 12. explainability_reports
# ---------------------------------------------------------------------------


class ExplainabilityReport(Base):
    """
    Stores the full explainability report for each assistant response.
    1:1 with the assistant Conversation message (via conversation_id).
    Required for clinical audit trail and regulatory compliance.
    """
    __tablename__ = "explainability_reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    trace_id: Mapped[str] = mapped_column(String(36), nullable=False)
    overall_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    confidence_breakdown: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reasoning_chain: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    hypotheses: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    evidence_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    patient_friendly_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    limitations: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    disclaimer: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    # Relationships
    conversation: Mapped["Conversation"] = relationship(back_populates="explainability_report")

    __table_args__ = (
        Index("idx_explain_trace", "trace_id"),
        Index("idx_explain_confidence", "overall_confidence", "created_at"),
        Index(
            "idx_explain_low_confidence",
            "overall_confidence",
            postgresql_where=text("overall_confidence < 0.6"),
        ),
    )

    def __repr__(self) -> str:
        return f"<ExplainabilityReport trace={self.trace_id[:8]} conf={self.overall_confidence}>"


# ---------------------------------------------------------------------------
# 13. clinical_recommendations
# ---------------------------------------------------------------------------


class ClinicalRecommendation(Base):
    """
    Individual clinical recommendations generated per conversation.
    One conversation can produce multiple recommendations.
    Enables tracking which recommendations were acted upon.
    """
    __tablename__ = "clinical_recommendations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    trace_id: Mapped[str] = mapped_column(String(36), nullable=False)
    category: Mapped[str] = mapped_column(String(30), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    priority: Mapped[str] = mapped_column(String(20), nullable=False, default="routine")
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    evidence_basis: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    target_audience: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    contraindications: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    was_acted_upon: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    # Relationships
    conversation: Mapped["Conversation"] = relationship(back_populates="recommendations")

    __table_args__ = (
        CheckConstraint(
            "category IN ('early_detection', 'screening', 'treatment', 'lifestyle', 'referral', 'monitoring', 'preventive', 'general')",
            name="ck_recommendation_category",
        ),
        CheckConstraint(
            "priority IN ('critical', 'high', 'routine', 'low')",
            name="ck_recommendation_priority",
        ),
        Index("idx_rec_conversation", "conversation_id"),
        Index("idx_rec_trace", "trace_id"),
        Index("idx_rec_category_priority", "category", "priority", "created_at"),
        Index(
            "idx_rec_critical",
            "priority",
            postgresql_where=text("priority IN ('critical', 'high')"),
        ),
        Index(
            "idx_rec_unacted",
            "was_acted_upon",
            postgresql_where=text("was_acted_upon IS NULL"),
        ),
    )

    def __repr__(self) -> str:
        return f"<ClinicalRecommendation {self.category}/{self.priority} conf={self.confidence}>"


# ---------------------------------------------------------------------------
# 14. context_analyses
# ---------------------------------------------------------------------------


class ContextAnalysis(Base):
    """
    Stores per-conversation context analysis: extracted symptoms,
    behavioral patterns, risk factors, urgency assessment.
    1:1 with assistant Conversation message.
    """
    __tablename__ = "context_analyses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    trace_id: Mapped[str] = mapped_column(String(36), nullable=False)
    clinical_urgency: Mapped[str] = mapped_column(String(20), nullable=False, default="routine")
    symptoms_extracted: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    symptom_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    behavioral_patterns: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    risk_factors: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    temporal_context: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    longitudinal_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    wearable_data_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    # Relationships
    conversation: Mapped["Conversation"] = relationship(back_populates="context_analysis")

    __table_args__ = (
        CheckConstraint(
            "clinical_urgency IN ('emergency', 'urgent', 'semi_urgent', 'routine', 'informational')",
            name="ck_context_urgency",
        ),
        Index("idx_context_trace", "trace_id"),
        Index(
            "idx_context_urgency",
            "clinical_urgency", "created_at",
            postgresql_where=text("clinical_urgency IN ('emergency', 'urgent')"),
        ),
        Index("idx_context_symptoms", "symptom_count", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<ContextAnalysis urgency={self.clinical_urgency} symptoms={self.symptom_count}>"


# ---------------------------------------------------------------------------
# 15. knowledge_gaps
# ---------------------------------------------------------------------------


class KnowledgeGap(Base):
    """
    Persistent tracking of identified knowledge gaps across all interactions.
    Updated incrementally — occurrence_count and avg_confidence evolve over time.
    """
    __tablename__ = "knowledge_gaps"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    domain: Mapped[str] = mapped_column(String(50), nullable=False)
    topic: Mapped[str] = mapped_column(String(100), nullable=False)
    severity: Mapped[str] = mapped_column(String(20), nullable=False, default="moderate")
    occurrence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    avg_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    sample_queries: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    missing_evidence_types: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    recommended_action: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    first_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    is_resolved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Relationships
    occurrences: Mapped[list["KnowledgeGapOccurrence"]] = relationship(
        back_populates="gap", cascade="all, delete-orphan"
    )

    __table_args__ = (
        CheckConstraint(
            "severity IN ('critical', 'high', 'moderate', 'low')",
            name="ck_gap_severity",
        ),
        UniqueConstraint("domain", "topic", name="uq_gap_domain_topic"),
        Index("idx_gaps_domain", "domain", "severity"),
        Index("idx_gaps_severity", "severity", "occurrence_count"),
        Index(
            "idx_gaps_unresolved",
            "is_resolved", "severity",
            postgresql_where=text("is_resolved = FALSE"),
        ),
        Index("idx_gaps_last_seen", "last_seen"),
    )

    def __repr__(self) -> str:
        return f"<KnowledgeGap {self.domain}:{self.topic} sev={self.severity} n={self.occurrence_count}>"


# ---------------------------------------------------------------------------
# 16. knowledge_gap_occurrences
# ---------------------------------------------------------------------------


class KnowledgeGapOccurrence(Base):
    """
    Individual interaction that triggered a knowledge gap detection.
    Links gaps back to specific conversations for drill-down analysis.
    """
    __tablename__ = "knowledge_gap_occurrences"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    gap_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("knowledge_gaps.id", ondelete="CASCADE"), nullable=False
    )
    conversation_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True
    )
    trace_id: Mapped[str] = mapped_column(String(36), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    query_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    # Relationships
    gap: Mapped["KnowledgeGap"] = relationship(back_populates="occurrences")

    __table_args__ = (
        Index("idx_gap_occ_gap", "gap_id", "created_at"),
        Index("idx_gap_occ_conversation", "conversation_id"),
        Index("idx_gap_occ_trace", "trace_id"),
    )

    def __repr__(self) -> str:
        return f"<KnowledgeGapOccurrence gap={self.gap_id[:8]} conf={self.confidence}>"


# ═══════════════════════════════════════════════════════════════════════════
# DOMAIN 4 — REVIEW & LEARNING  (3 tables)
# ═══════════════════════════════════════════════════════════════════════════


# ---------------------------------------------------------------------------
# 17. hitl_reviews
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
    trigger_reason: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    reviewer_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    corrected_response: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    review_duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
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
        Index("idx_hitl_trigger", "trigger_reason", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<HITLReview {self.id[:8]} status={self.status}>"


# ---------------------------------------------------------------------------
# 18. rl_feedback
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
    feedback_source: Mapped[str] = mapped_column(String(20), nullable=False, default="human")
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    # Relationships
    conversation: Mapped[Optional["Conversation"]] = relationship(back_populates="rl_feedbacks")
    reviewer: Mapped[Optional["User"]] = relationship(back_populates="rl_reviews")

    __table_args__ = (
        CheckConstraint("reward >= 0.0 AND reward <= 1.0", name="ck_rl_reward_range"),
        CheckConstraint(
            "feedback_source IN ('human', 'auto', 'hitl')",
            name="ck_rl_feedback_source",
        ),
        Index("idx_rl_feedback_trace", "trace_id"),
        Index("idx_rl_feedback_created", "created_at"),
        Index("idx_rl_feedback_reviewer", "reviewer_id"),
        Index("idx_rl_feedback_source", "feedback_source", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<RLFeedback {self.id[:8]} reward={self.reward}>"


# ---------------------------------------------------------------------------
# 19. rl_policy_checkpoints
# ---------------------------------------------------------------------------


class RLPolicyCheckpoint(Base):
    __tablename__ = "rl_policy_checkpoints"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    checkpoint_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    weights: Mapped[str] = mapped_column(Text, nullable=False)
    bias: Mapped[float] = mapped_column(Float, nullable=False)
    baseline: Mapped[float] = mapped_column(Float, nullable=False)
    learning_rate: Mapped[float] = mapped_column(Float, nullable=False)
    total_feedback: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    avg_reward: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    parent_checkpoint_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("rl_policy_checkpoints.id", ondelete="SET NULL"), nullable=True
    )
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


# ═══════════════════════════════════════════════════════════════════════════
# DOMAIN 5 — DATA & AUDIT  (4 tables)
# ═══════════════════════════════════════════════════════════════════════════


# ---------------------------------------------------------------------------
# 20. ontology_cache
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
# 21. mcp_call_log
# ---------------------------------------------------------------------------


class MCPCallLog(Base):
    __tablename__ = "mcp_call_log"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    trace_id: Mapped[str] = mapped_column(String(36), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(100), nullable=False)
    parameters: Mapped[Optional[str]] = mapped_column(Text, nullable=True, default="{}")
    response: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    response_size_bytes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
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
        Index("idx_mcp_log_duration", "tool_name", "duration_ms"),
    )

    def __repr__(self) -> str:
        return f"<MCPCallLog {self.tool_name} status={self.status}>"


# ---------------------------------------------------------------------------
# 22. guardrail_events
# ---------------------------------------------------------------------------


class GuardrailEvent(Base):
    __tablename__ = "guardrail_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    trace_id: Mapped[str] = mapped_column(String(36), nullable=False)
    guardrail_type: Mapped[str] = mapped_column(String(20), nullable=False)
    action: Mapped[str] = mapped_column(String(20), nullable=False)
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    original_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    redacted_fields: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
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
# 23. audit_log
# ---------------------------------------------------------------------------


class AuditLog(Base):
    """
    General-purpose immutable audit trail for security-sensitive operations.
    Covers: login, logout, permission changes, data access, consent changes,
    admin actions, configuration changes.
    """
    __tablename__ = "audit_log"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    user_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    action: Mapped[str] = mapped_column(String(50), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(50), nullable=False)
    resource_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    details: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ip_address: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    user_agent: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    outcome: Mapped[str] = mapped_column(String(20), nullable=False, default="success")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)

    # Relationships
    user: Mapped[Optional["User"]] = relationship(back_populates="audit_logs")

    __table_args__ = (
        CheckConstraint(
            "outcome IN ('success', 'denied', 'error')",
            name="ck_audit_outcome",
        ),
        Index("idx_audit_user", "user_id", "created_at"),
        Index("idx_audit_action", "action", "created_at"),
        Index("idx_audit_resource", "resource_type", "resource_id"),
        Index("idx_audit_created", "created_at"),
        Index(
            "idx_audit_denied",
            "outcome",
            postgresql_where=text("outcome = 'denied'"),
        ),
    )

    def __repr__(self) -> str:
        return f"<AuditLog {self.action} {self.resource_type} outcome={self.outcome}>"


# ═══════════════════════════════════════════════════════════════════════════
# DOMAIN 6 — INFRASTRUCTURE  (3 tables)
# ═══════════════════════════════════════════════════════════════════════════


# ---------------------------------------------------------------------------
# 24. working_memory_kv (PostgreSQL fallback for Redis)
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
# 25. system_config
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


# ---------------------------------------------------------------------------
# 26. ehr_connections
# ---------------------------------------------------------------------------


class EHRConnection(Base):
    """
    Registered external EHR/FHIR server configurations.
    Credentials are encrypted at rest (application-level encryption).
    """
    __tablename__ = "ehr_connections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_default)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    base_url: Mapped[str] = mapped_column(String(500), nullable=False)
    auth_type: Mapped[str] = mapped_column(String(30), nullable=False, default="bearer")
    encrypted_credentials: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    fhir_version: Mapped[str] = mapped_column(String(10), nullable=False, default="R4")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    last_sync_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    last_sync_status: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now, onupdate=_now)

    __table_args__ = (
        CheckConstraint(
            "auth_type IN ('bearer', 'basic', 'oauth2', 'client_credentials', 'none')",
            name="ck_ehr_auth_type",
        ),
        Index("idx_ehr_active", "is_active", postgresql_where=text("is_active = TRUE")),
    )

    def __repr__(self) -> str:
        return f"<EHRConnection {self.name} url={self.base_url[:30]}>"
