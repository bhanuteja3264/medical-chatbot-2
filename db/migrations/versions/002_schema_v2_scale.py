"""Schema v2 — 26 tables for 10K DAU scale

Adds 13 new tables, enhances 10 existing tables with new columns and indexes.

New tables:
    user_api_keys, user_auth_tokens, patient_consents, patient_health_records,
    conversation_attachments, wearable_readings, explainability_reports,
    clinical_recommendations, context_analyses, knowledge_gaps,
    knowledge_gap_occurrences, audit_log, ehr_connections

Enhanced tables:
    users (password_hash, mfa_secret, failed_login_count, locked_until)
    patients (abha_id, display_name, phone_hash, email_hash, blood_group, etc.)
    sessions (client_type, client_version)
    conversations (response_time_ms, model_used)
    pipeline_traces (retry_count)
    hitl_reviews (trigger_reason, review_duration_ms)
    rl_feedback (feedback_source)
    rl_policy_checkpoints (parent_checkpoint_id self-FK)
    mcp_call_log (response_size_bytes)

Revision ID: 002_v2_scale
Revises: 001_initial
Create Date: 2025-01-28
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "002_v2_scale"
down_revision: Union[str, None] = "001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ═══════════════════════════════════════════════════════════════════
    # PART 1 — ALTER EXISTING TABLES (add new columns)
    # ═══════════════════════════════════════════════════════════════════

    # --- users ---
    op.add_column("users", sa.Column("password_hash", sa.String(512), nullable=True))
    op.add_column("users", sa.Column("mfa_secret", sa.String(255), nullable=True))
    op.add_column("users", sa.Column("failed_login_count", sa.Integer, nullable=False, server_default=sa.text("0")))
    op.add_column("users", sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True))

    # --- patients ---
    op.add_column("patients", sa.Column("abha_id", sa.String(19), nullable=True))
    op.add_column("patients", sa.Column("display_name", sa.String(255), nullable=True))
    op.add_column("patients", sa.Column("date_of_birth", sa.String(10), nullable=True))
    op.add_column("patients", sa.Column("gender", sa.String(20), nullable=True))
    op.add_column("patients", sa.Column("phone_hash", sa.String(64), nullable=True))
    op.add_column("patients", sa.Column("email_hash", sa.String(64), nullable=True))
    op.add_column("patients", sa.Column("address_district", sa.String(100), nullable=True))
    op.add_column("patients", sa.Column("blood_group", sa.String(5), nullable=True))
    op.add_column("patients", sa.Column("emergency_contact_hash", sa.String(64), nullable=True))
    op.add_column("patients", sa.Column("is_deleted", sa.Boolean, nullable=False, server_default=sa.text("0")))
    op.add_column("patients", sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()))
    op.create_unique_constraint("uq_patients_abha", "patients", ["abha_id"])

    # --- sessions ---
    op.add_column("sessions", sa.Column("client_type", sa.String(30), nullable=True))
    op.add_column("sessions", sa.Column("client_version", sa.String(30), nullable=True))

    # --- conversations ---
    op.add_column("conversations", sa.Column("response_time_ms", sa.Integer, nullable=True))
    op.add_column("conversations", sa.Column("model_used", sa.String(100), nullable=True))

    # --- pipeline_traces ---
    op.add_column("pipeline_traces", sa.Column("retry_count", sa.Integer, nullable=False, server_default=sa.text("0")))

    # --- hitl_reviews ---
    op.add_column("hitl_reviews", sa.Column("trigger_reason", sa.String(50), nullable=True))
    op.add_column("hitl_reviews", sa.Column("review_duration_ms", sa.Integer, nullable=True))

    # --- rl_feedback ---
    op.add_column("rl_feedback", sa.Column("feedback_source", sa.String(20), nullable=False, server_default="human"))

    # --- rl_policy_checkpoints ---
    op.add_column(
        "rl_policy_checkpoints",
        sa.Column(
            "parent_checkpoint_id",
            sa.String(36),
            sa.ForeignKey("rl_policy_checkpoints.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )

    # --- mcp_call_log ---
    op.add_column("mcp_call_log", sa.Column("response_size_bytes", sa.Integer, nullable=True))

    # ═══════════════════════════════════════════════════════════════════
    # PART 2 — CREATE NEW TABLES (13 tables)
    # ═══════════════════════════════════════════════════════════════════

    # --- user_api_keys ---
    op.create_table(
        "user_api_keys",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("key_hash", sa.String(64), unique=True, nullable=False),
        sa.Column("key_prefix", sa.String(8), nullable=False),
        sa.Column("label", sa.String(100), nullable=True),
        sa.Column("scopes", sa.Text, nullable=True, server_default="[]"),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default=sa.text("1")),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("idx_api_keys_hash", "user_api_keys", ["key_hash"])
    op.create_index("idx_api_keys_user", "user_api_keys", ["user_id"])

    # --- user_auth_tokens ---
    op.create_table(
        "user_auth_tokens",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("token_hash", sa.String(64), unique=True, nullable=False),
        sa.Column("device_fingerprint", sa.String(255), nullable=True),
        sa.Column("ip_address", sa.String(45), nullable=True),
        sa.Column("is_revoked", sa.Boolean, nullable=False, server_default=sa.text("0")),
        sa.Column("issued_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("idx_auth_tokens_hash", "user_auth_tokens", ["token_hash"])
    op.create_index("idx_auth_tokens_user", "user_auth_tokens", ["user_id"])

    # --- patient_consents ---
    op.create_table(
        "patient_consents",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("patient_id", sa.String(36), sa.ForeignKey("patients.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("consent_type", sa.String(50), nullable=False),
        sa.Column("action", sa.String(10), nullable=False),
        sa.Column("purpose", sa.Text, nullable=True),
        sa.Column("granted_to", sa.String(255), nullable=True),
        sa.Column("ip_address", sa.String(45), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("metadata", sa.Text, nullable=True),
        sa.CheckConstraint("action IN ('grant', 'revoke')", name="ck_consent_action"),
        sa.CheckConstraint(
            "consent_type IN ('data_sharing', 'treatment', 'research', 'ai_processing', 'ehr_access', 'wearable_collection', 'general')",
            name="ck_consent_type",
        ),
    )
    op.create_index("idx_consents_patient_type", "patient_consents", ["patient_id", "consent_type", "created_at"])
    op.create_index("idx_consents_created", "patient_consents", ["created_at"])

    # --- patient_health_records ---
    op.create_table(
        "patient_health_records",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("patient_id", sa.String(36), sa.ForeignKey("patients.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("record_type", sa.String(30), nullable=False),
        sa.Column("source_system", sa.String(50), nullable=False, server_default="manual"),
        sa.Column("source_record_id", sa.String(255), nullable=True),
        sa.Column("summary", sa.Text, nullable=False),
        sa.Column("coded_diagnosis", sa.String(20), nullable=True),
        sa.Column("data", sa.Text, nullable=True, server_default="{}"),
        sa.Column("effective_date", sa.DateTime(timezone=True), nullable=True),
        sa.Column("provider_name", sa.String(255), nullable=True),
        sa.Column("is_verified", sa.Boolean, nullable=False, server_default=sa.text("0")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("metadata", sa.Text, nullable=True),
        sa.CheckConstraint(
            "record_type IN ('lab_result', 'prescription', 'diagnosis', 'procedure', 'imaging', 'discharge_summary', 'clinical_note', 'vaccination', 'vitals', 'other')",
            name="ck_health_record_type",
        ),
    )
    op.create_index("idx_health_records_patient", "patient_health_records", ["patient_id", "record_type", "effective_date"])
    op.create_index("idx_health_records_source", "patient_health_records", ["source_system", "source_record_id"])
    op.create_index("idx_health_records_effective", "patient_health_records", ["effective_date"])

    # --- conversation_attachments ---
    op.create_table(
        "conversation_attachments",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("conversation_id", sa.String(36), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("file_type", sa.String(20), nullable=False),
        sa.Column("mime_type", sa.String(100), nullable=False),
        sa.Column("file_name", sa.String(255), nullable=False),
        sa.Column("file_size_bytes", sa.Integer, nullable=False),
        sa.Column("storage_path", sa.String(500), nullable=False),
        sa.Column("checksum_sha256", sa.String(64), nullable=False),
        sa.Column("processing_status", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("processing_result", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "file_type IN ('image', 'audio', 'wearable', 'document', 'other')",
            name="ck_attachment_type",
        ),
        sa.CheckConstraint(
            "processing_status IN ('pending', 'processing', 'completed', 'failed')",
            name="ck_attachment_processing",
        ),
    )
    op.create_index("idx_attachments_conversation", "conversation_attachments", ["conversation_id"])
    op.create_index("idx_attachments_type", "conversation_attachments", ["file_type", "created_at"])

    # --- wearable_readings ---
    op.create_table(
        "wearable_readings",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("patient_id", sa.String(36), sa.ForeignKey("patients.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("reading_type", sa.String(20), nullable=False),
        sa.Column("device_id", sa.String(100), nullable=True),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("duration_seconds", sa.Float, nullable=True),
        # HRV metrics
        sa.Column("mean_hr_bpm", sa.Float, nullable=True),
        sa.Column("sdnn_ms", sa.Float, nullable=True),
        sa.Column("rmssd_ms", sa.Float, nullable=True),
        sa.Column("pnn50_pct", sa.Float, nullable=True),
        sa.Column("lf_hf_ratio", sa.Float, nullable=True),
        # EDA metrics
        sa.Column("mean_scl_us", sa.Float, nullable=True),
        sa.Column("scl_std", sa.Float, nullable=True),
        sa.Column("scr_count", sa.Integer, nullable=True),
        sa.Column("stress_index", sa.Float, nullable=True),
        # Interpretation
        sa.Column("interpretation", sa.Text, nullable=True),
        sa.Column("risk_flags", sa.Text, nullable=True),
        sa.Column("data", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "reading_type IN ('hrv', 'eda', 'combined')",
            name="ck_wearable_type",
        ),
    )
    op.create_index("idx_wearable_patient_time", "wearable_readings", ["patient_id", "reading_type", "recorded_at"])
    op.create_index("idx_wearable_recorded", "wearable_readings", ["recorded_at"])

    # --- explainability_reports ---
    op.create_table(
        "explainability_reports",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("conversation_id", sa.String(36), sa.ForeignKey("conversations.id", ondelete="CASCADE"), unique=True, nullable=False),
        sa.Column("trace_id", sa.String(36), nullable=False),
        sa.Column("overall_confidence", sa.Float, nullable=False),
        sa.Column("confidence_breakdown", sa.Text, nullable=True),
        sa.Column("reasoning_chain", sa.Text, nullable=True),
        sa.Column("hypotheses", sa.Text, nullable=True),
        sa.Column("evidence_summary", sa.Text, nullable=True),
        sa.Column("patient_friendly_summary", sa.Text, nullable=True),
        sa.Column("limitations", sa.Text, nullable=True),
        sa.Column("disclaimer", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("idx_explain_trace", "explainability_reports", ["trace_id"])
    op.create_index("idx_explain_confidence", "explainability_reports", ["overall_confidence", "created_at"])

    # --- clinical_recommendations ---
    op.create_table(
        "clinical_recommendations",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("conversation_id", sa.String(36), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("trace_id", sa.String(36), nullable=False),
        sa.Column("category", sa.String(30), nullable=False),
        sa.Column("title", sa.String(255), nullable=False),
        sa.Column("description", sa.Text, nullable=False),
        sa.Column("priority", sa.String(20), nullable=False, server_default="routine"),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("evidence_basis", sa.Text, nullable=True),
        sa.Column("target_audience", sa.String(50), nullable=True),
        sa.Column("contraindications", sa.Text, nullable=True),
        sa.Column("was_acted_upon", sa.Boolean, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "category IN ('early_detection', 'screening', 'treatment', 'lifestyle', 'referral', 'monitoring', 'preventive', 'general')",
            name="ck_recommendation_category",
        ),
        sa.CheckConstraint(
            "priority IN ('critical', 'high', 'routine', 'low')",
            name="ck_recommendation_priority",
        ),
    )
    op.create_index("idx_rec_conversation", "clinical_recommendations", ["conversation_id"])
    op.create_index("idx_rec_trace", "clinical_recommendations", ["trace_id"])
    op.create_index("idx_rec_category_priority", "clinical_recommendations", ["category", "priority", "created_at"])

    # --- context_analyses ---
    op.create_table(
        "context_analyses",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("conversation_id", sa.String(36), sa.ForeignKey("conversations.id", ondelete="CASCADE"), unique=True, nullable=False),
        sa.Column("trace_id", sa.String(36), nullable=False),
        sa.Column("clinical_urgency", sa.String(20), nullable=False, server_default="routine"),
        sa.Column("symptoms_extracted", sa.Text, nullable=True),
        sa.Column("symptom_count", sa.Integer, nullable=False, server_default=sa.text("0")),
        sa.Column("behavioral_patterns", sa.Text, nullable=True),
        sa.Column("risk_factors", sa.Text, nullable=True),
        sa.Column("temporal_context", sa.Text, nullable=True),
        sa.Column("longitudinal_summary", sa.Text, nullable=True),
        sa.Column("wearable_data_used", sa.Boolean, nullable=False, server_default=sa.text("0")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "clinical_urgency IN ('emergency', 'urgent', 'semi_urgent', 'routine', 'informational')",
            name="ck_context_urgency",
        ),
    )
    op.create_index("idx_context_trace", "context_analyses", ["trace_id"])
    op.create_index("idx_context_symptoms", "context_analyses", ["symptom_count", "created_at"])

    # --- knowledge_gaps ---
    op.create_table(
        "knowledge_gaps",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("domain", sa.String(50), nullable=False),
        sa.Column("topic", sa.String(100), nullable=False),
        sa.Column("severity", sa.String(20), nullable=False, server_default="moderate"),
        sa.Column("occurrence_count", sa.Integer, nullable=False, server_default=sa.text("1")),
        sa.Column("avg_confidence", sa.Float, nullable=False),
        sa.Column("sample_queries", sa.Text, nullable=True),
        sa.Column("missing_evidence_types", sa.Text, nullable=True),
        sa.Column("recommended_action", sa.Text, nullable=True),
        sa.Column("first_seen", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("last_seen", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("is_resolved", sa.Boolean, nullable=False, server_default=sa.text("0")),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "severity IN ('critical', 'high', 'moderate', 'low')",
            name="ck_gap_severity",
        ),
    )
    op.create_unique_constraint("uq_gap_domain_topic", "knowledge_gaps", ["domain", "topic"])
    op.create_index("idx_gaps_domain", "knowledge_gaps", ["domain", "severity"])
    op.create_index("idx_gaps_severity", "knowledge_gaps", ["severity", "occurrence_count"])
    op.create_index("idx_gaps_last_seen", "knowledge_gaps", ["last_seen"])

    # --- knowledge_gap_occurrences ---
    op.create_table(
        "knowledge_gap_occurrences",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("gap_id", sa.String(36), sa.ForeignKey("knowledge_gaps.id", ondelete="CASCADE"), nullable=False),
        sa.Column("conversation_id", sa.String(36), sa.ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True),
        sa.Column("trace_id", sa.String(36), nullable=False),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("query_text", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("idx_gap_occ_gap", "knowledge_gap_occurrences", ["gap_id", "created_at"])
    op.create_index("idx_gap_occ_conversation", "knowledge_gap_occurrences", ["conversation_id"])
    op.create_index("idx_gap_occ_trace", "knowledge_gap_occurrences", ["trace_id"])

    # --- audit_log ---
    op.create_table(
        "audit_log",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("action", sa.String(50), nullable=False),
        sa.Column("resource_type", sa.String(50), nullable=False),
        sa.Column("resource_id", sa.String(36), nullable=True),
        sa.Column("details", sa.Text, nullable=True),
        sa.Column("ip_address", sa.String(45), nullable=True),
        sa.Column("user_agent", sa.String(500), nullable=True),
        sa.Column("outcome", sa.String(20), nullable=False, server_default="success"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "outcome IN ('success', 'denied', 'error')",
            name="ck_audit_outcome",
        ),
    )
    op.create_index("idx_audit_user", "audit_log", ["user_id", "created_at"])
    op.create_index("idx_audit_action", "audit_log", ["action", "created_at"])
    op.create_index("idx_audit_resource", "audit_log", ["resource_type", "resource_id"])
    op.create_index("idx_audit_created", "audit_log", ["created_at"])

    # --- ehr_connections ---
    op.create_table(
        "ehr_connections",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("base_url", sa.String(500), nullable=False),
        sa.Column("auth_type", sa.String(30), nullable=False, server_default="bearer"),
        sa.Column("encrypted_credentials", sa.Text, nullable=True),
        sa.Column("fhir_version", sa.String(10), nullable=False, server_default="R4"),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default=sa.text("1")),
        sa.Column("last_sync_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_sync_status", sa.String(20), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "auth_type IN ('bearer', 'basic', 'oauth2', 'client_credentials', 'none')",
            name="ck_ehr_auth_type",
        ),
    )


def downgrade() -> None:
    # Drop new tables (reverse dependency order)
    op.drop_table("ehr_connections")
    op.drop_table("audit_log")
    op.drop_table("knowledge_gap_occurrences")
    op.drop_table("knowledge_gaps")
    op.drop_table("context_analyses")
    op.drop_table("clinical_recommendations")
    op.drop_table("explainability_reports")
    op.drop_table("wearable_readings")
    op.drop_table("conversation_attachments")
    op.drop_table("patient_health_records")
    op.drop_table("patient_consents")
    op.drop_table("user_auth_tokens")
    op.drop_table("user_api_keys")

    # Remove added columns from existing tables
    op.drop_column("mcp_call_log", "response_size_bytes")
    op.drop_column("rl_policy_checkpoints", "parent_checkpoint_id")
    op.drop_column("rl_feedback", "feedback_source")
    op.drop_column("hitl_reviews", "review_duration_ms")
    op.drop_column("hitl_reviews", "trigger_reason")
    op.drop_column("pipeline_traces", "retry_count")
    op.drop_column("conversations", "model_used")
    op.drop_column("conversations", "response_time_ms")
    op.drop_column("sessions", "client_version")
    op.drop_column("sessions", "client_type")
    op.drop_constraint("uq_patients_abha", "patients")
    op.drop_column("patients", "updated_at")
    op.drop_column("patients", "is_deleted")
    op.drop_column("patients", "emergency_contact_hash")
    op.drop_column("patients", "blood_group")
    op.drop_column("patients", "address_district")
    op.drop_column("patients", "email_hash")
    op.drop_column("patients", "phone_hash")
    op.drop_column("patients", "gender")
    op.drop_column("patients", "date_of_birth")
    op.drop_column("patients", "display_name")
    op.drop_column("patients", "abha_id")
    op.drop_column("users", "locked_until")
    op.drop_column("users", "failed_login_count")
    op.drop_column("users", "mfa_secret")
    op.drop_column("users", "password_hash")
