"""
Database package — SQLAlchemy 2.0 async ORM models, connection pool, and repositories.

Provides the PostgreSQL persistence layer for the Medical AI Chat Assistant.
Falls back to SQLite for local development / testing when PostgreSQL is unavailable.

26 tables across 6 domains:
  IDENTITY:  users, user_api_keys, user_auth_tokens, patients, patient_consents, patient_health_records
  CLINICAL:  sessions, conversations, conversation_attachments, wearable_readings
  PIPELINE:  pipeline_traces, explainability_reports, clinical_recommendations,
             context_analyses, knowledge_gaps, knowledge_gap_occurrences
  REVIEW:    hitl_reviews, rl_feedback, rl_policy_checkpoints
  DATA:      ontology_cache, mcp_call_log, guardrail_events, audit_log
  INFRA:     working_memory_kv, system_config, ehr_connections
"""

from db.models import (
    Base,
    # Domain 1 — Identity
    User,
    UserAPIKey,
    UserAuthToken,
    Patient,
    PatientConsent,
    PatientHealthRecord,
    # Domain 2 — Clinical Sessions
    Session,
    Conversation,
    ConversationAttachment,
    WearableReading,
    # Domain 3 — Pipeline & AI Analysis
    PipelineTrace,
    ExplainabilityReport,
    ClinicalRecommendation,
    ContextAnalysis,
    KnowledgeGap,
    KnowledgeGapOccurrence,
    # Domain 4 — Review & Learning
    HITLReview,
    RLFeedback,
    RLPolicyCheckpoint,
    # Domain 5 — Data & Audit
    OntologyCache,
    MCPCallLog,
    GuardrailEvent,
    AuditLog,
    # Domain 6 — Infrastructure
    WorkingMemoryKV,
    SystemConfig,
    EHRConnection,
)
from db.engine import get_engine, get_async_session, init_db

__all__ = [
    "Base",
    # Identity
    "User",
    "UserAPIKey",
    "UserAuthToken",
    "Patient",
    "PatientConsent",
    "PatientHealthRecord",
    # Clinical
    "Session",
    "Conversation",
    "ConversationAttachment",
    "WearableReading",
    # Pipeline
    "PipelineTrace",
    "ExplainabilityReport",
    "ClinicalRecommendation",
    "ContextAnalysis",
    "KnowledgeGap",
    "KnowledgeGapOccurrence",
    # Review
    "HITLReview",
    "RLFeedback",
    "RLPolicyCheckpoint",
    # Data & Audit
    "OntologyCache",
    "MCPCallLog",
    "GuardrailEvent",
    "AuditLog",
    # Infrastructure
    "WorkingMemoryKV",
    "SystemConfig",
    "EHRConnection",
    # Engine
    "get_engine",
    "get_async_session",
    "init_db",
]
