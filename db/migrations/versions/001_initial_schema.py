"""Initial schema — 12 tables for Medical AI Chat Assistant

Revision ID: 001_initial
Revises: None
Create Date: 2025-01-27
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. users
    op.create_table(
        "users",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("external_id", sa.String(255), unique=True, nullable=True),
        sa.Column("email", sa.String(320), unique=True, nullable=False),
        sa.Column("display_name", sa.String(255), nullable=False),
        sa.Column("role", sa.String(50), nullable=False, server_default="clinician"),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default=sa.text("1")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("metadata", sa.Text, nullable=True),
        sa.CheckConstraint("role IN ('clinician', 'physician', 'admin', 'system')", name="ck_users_role"),
    )

    # 2. patients
    op.create_table(
        "patients",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("external_id", sa.String(255), unique=True, nullable=False),
        sa.Column("display_label", sa.String(255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("metadata", sa.Text, nullable=True),
    )

    # 3. sessions
    op.create_table(
        "sessions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("patient_id", sa.String(36), sa.ForeignKey("patients.id", ondelete="SET NULL"), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("last_active_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("message_count", sa.Integer, nullable=False, server_default=sa.text("0")),
        sa.Column("status", sa.String(20), nullable=False, server_default="active"),
        sa.Column("metadata", sa.Text, nullable=True),
        sa.CheckConstraint("status IN ('active', 'idle', 'ended', 'expired')", name="ck_sessions_status"),
    )
    op.create_index("idx_sessions_user_id", "sessions", ["user_id"])
    op.create_index("idx_sessions_patient_id", "sessions", ["patient_id"])
    op.create_index("idx_sessions_last_active", "sessions", ["last_active_at"])

    # 4. conversations
    op.create_table(
        "conversations",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("session_id", sa.String(36), sa.ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("trace_id", sa.String(36), nullable=False),
        sa.Column("sequence_num", sa.Integer, nullable=False),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("content_tokens", sa.Integer, nullable=True),
        sa.Column("raw_query", sa.Text, nullable=True),
        sa.Column("anonymized", sa.Boolean, nullable=False, server_default=sa.text("0")),
        sa.Column("intent", sa.String(50), nullable=True),
        sa.Column("confidence", sa.Float, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("metadata", sa.Text, nullable=True),
        sa.CheckConstraint("role IN ('user', 'assistant', 'system')", name="ck_conversations_role"),
    )
    op.create_index("idx_conversations_session_seq", "conversations", ["session_id", "sequence_num"])
    op.create_index("idx_conversations_trace_id", "conversations", ["trace_id"])
    op.create_index("idx_conversations_created", "conversations", ["created_at"])

    # 5. pipeline_traces
    op.create_table(
        "pipeline_traces",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("conversation_id", sa.String(36), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("trace_id", sa.String(36), nullable=False),
        sa.Column("node_name", sa.String(50), nullable=False),
        sa.Column("node_order", sa.Integer, nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_ms", sa.Integer, nullable=True),
        sa.Column("status", sa.String(20), nullable=False, server_default="completed"),
        sa.Column("input_hash", sa.String(64), nullable=True),
        sa.Column("output_summary", sa.Text, nullable=True),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column("metadata", sa.Text, nullable=True),
        sa.CheckConstraint("status IN ('started', 'completed', 'failed', 'skipped')", name="ck_traces_status"),
    )
    op.create_index("idx_traces_conversation_id", "pipeline_traces", ["conversation_id"])
    op.create_index("idx_traces_trace_id_order", "pipeline_traces", ["trace_id", "node_order"])
    op.create_index("idx_traces_started", "pipeline_traces", ["started_at"])

    # 6. hitl_reviews
    op.create_table(
        "hitl_reviews",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("conversation_id", sa.String(36), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("trace_id", sa.String(36), nullable=False),
        sa.Column("status", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("priority", sa.Integer, nullable=False, server_default=sa.text("0")),
        sa.Column("assigned_to", sa.String(36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("original_query", sa.Text, nullable=False),
        sa.Column("original_response", sa.Text, nullable=False),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("reviewer_notes", sa.Text, nullable=True),
        sa.Column("corrected_response", sa.Text, nullable=True),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("metadata", sa.Text, nullable=True),
        sa.CheckConstraint(
            "status IN ('pending', 'assigned', 'approved', 'rejected', 'expired')",
            name="ck_hitl_status",
        ),
    )
    op.create_index("idx_hitl_trace", "hitl_reviews", ["trace_id"])
    op.create_index("idx_hitl_created", "hitl_reviews", ["created_at"])

    # 7. rl_feedback
    op.create_table(
        "rl_feedback",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("conversation_id", sa.String(36), sa.ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True),
        sa.Column("trace_id", sa.String(36), nullable=False),
        sa.Column("reviewer_id", sa.String(36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("reward", sa.Float, nullable=False),
        sa.Column("advantage", sa.Float, nullable=True),
        sa.Column("features", sa.Text, nullable=True),
        sa.Column("weights_before", sa.Text, nullable=True),
        sa.Column("weights_after", sa.Text, nullable=True),
        sa.Column("comment", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("reward >= 0.0 AND reward <= 1.0", name="ck_rl_reward_range"),
    )
    op.create_index("idx_rl_feedback_trace", "rl_feedback", ["trace_id"])
    op.create_index("idx_rl_feedback_created", "rl_feedback", ["created_at"])

    # 8. rl_policy_checkpoints
    op.create_table(
        "rl_policy_checkpoints",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("checkpoint_name", sa.String(100), nullable=True),
        sa.Column("weights", sa.Text, nullable=False),
        sa.Column("bias", sa.Float, nullable=False),
        sa.Column("baseline", sa.Float, nullable=False),
        sa.Column("learning_rate", sa.Float, nullable=False),
        sa.Column("total_feedback", sa.Integer, nullable=False, server_default=sa.text("0")),
        sa.Column("avg_reward", sa.Float, nullable=True),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default=sa.text("0")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("metadata", sa.Text, nullable=True),
    )
    op.create_index("idx_rl_checkpoints_created", "rl_policy_checkpoints", ["created_at"])

    # 9. ontology_cache
    op.create_table(
        "ontology_cache",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("source_system", sa.String(20), nullable=False),
        sa.Column("source_code", sa.String(50), nullable=False),
        sa.Column("target_system", sa.String(20), nullable=True),
        sa.Column("target_code", sa.String(50), nullable=True),
        sa.Column("description", sa.Text, nullable=True),
        sa.Column("mapping_type", sa.String(30), nullable=True),
        sa.Column("confidence", sa.Float, nullable=False, server_default=sa.text("1.0")),
        sa.Column("source", sa.String(50), nullable=False, server_default="mimic"),
        sa.Column("valid_from", sa.DateTime, nullable=True),
        sa.Column("valid_to", sa.DateTime, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(
            "source_system IN ('icd10', 'snomed_ct', 'loinc', 'rxnorm')",
            name="ck_ontology_source_system",
        ),
    )
    op.create_index("idx_ontology_source", "ontology_cache", ["source_system", "source_code"])
    op.create_unique_constraint(
        "uq_ontology_source_target",
        "ontology_cache",
        ["source_system", "source_code", "target_system", "target_code"],
    )

    # 10. mcp_call_log
    op.create_table(
        "mcp_call_log",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("trace_id", sa.String(36), nullable=False),
        sa.Column("tool_name", sa.String(100), nullable=False),
        sa.Column("parameters", sa.Text, nullable=True),
        sa.Column("response", sa.Text, nullable=True),
        sa.Column("status", sa.String(20), nullable=False, server_default="success"),
        sa.Column("duration_ms", sa.Integer, nullable=True),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("status IN ('success', 'error', 'timeout')", name="ck_mcp_status"),
    )
    op.create_index("idx_mcp_log_trace", "mcp_call_log", ["trace_id"])
    op.create_index("idx_mcp_log_tool", "mcp_call_log", ["tool_name", "created_at"])

    # 11. guardrail_events
    op.create_table(
        "guardrail_events",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("trace_id", sa.String(36), nullable=False),
        sa.Column("guardrail_type", sa.String(20), nullable=False),
        sa.Column("action", sa.String(20), nullable=False),
        sa.Column("reason", sa.Text, nullable=True),
        sa.Column("original_hash", sa.String(64), nullable=True),
        sa.Column("redacted_fields", sa.Text, nullable=True),
        sa.Column("phi_detected", sa.Boolean, nullable=False, server_default=sa.text("0")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("guardrail_type IN ('input', 'output')", name="ck_guardrail_type"),
        sa.CheckConstraint("action IN ('pass', 'block', 'redact', 'flag')", name="ck_guardrail_action"),
    )
    op.create_index("idx_guardrail_trace", "guardrail_events", ["trace_id"])

    # 12. working_memory_kv
    op.create_table(
        "working_memory_kv",
        sa.Column("agent_id", sa.String(100), primary_key=True),
        sa.Column("key", sa.String(500), primary_key=True),
        sa.Column("value", sa.Text, nullable=False),
        sa.Column("ttl_seconds", sa.Integer, nullable=False, server_default=sa.text("600")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("idx_wm_expires", "working_memory_kv", ["expires_at"])

    # 13. system_config
    op.create_table(
        "system_config",
        sa.Column("key", sa.String(200), primary_key=True),
        sa.Column("value", sa.Text, nullable=False),
        sa.Column("description", sa.Text, nullable=True),
        sa.Column("updated_by", sa.String(36), sa.ForeignKey("users.id"), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )


def downgrade() -> None:
    op.drop_table("system_config")
    op.drop_table("working_memory_kv")
    op.drop_table("guardrail_events")
    op.drop_table("mcp_call_log")
    op.drop_table("ontology_cache")
    op.drop_table("rl_policy_checkpoints")
    op.drop_table("rl_feedback")
    op.drop_table("hitl_reviews")
    op.drop_table("pipeline_traces")
    op.drop_table("conversations")
    op.drop_table("sessions")
    op.drop_table("patients")
    op.drop_table("users")
