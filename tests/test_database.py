"""
Tests for the database layer — models, engine, repositories.

Uses SQLite in-memory for fast, isolated tests.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from datetime import datetime, timezone

import pytest

# Force SQLite in-memory for tests
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"

from db.engine import get_engine, get_async_session, init_db, close_db, _get_session_factory
from db.models import Base
from db.repositories import (
    AuditLogRepository,
    ClinicalRecommendationRepository,
    ContextAnalysisRepository,
    ConversationAttachmentRepository,
    ConversationRepository,
    EHRConnectionRepository,
    ExplainabilityReportRepository,
    GuardrailEventRepository,
    HITLReviewRepository,
    KnowledgeGapRepository,
    MCPCallLogRepository,
    OntologyCacheRepository,
    PatientConsentRepository,
    PatientHealthRecordRepository,
    PatientRepository,
    PipelineTraceRepository,
    RLFeedbackRepository,
    SessionRepository,
    UserAPIKeyRepository,
    UserAuthTokenRepository,
    UserRepository,
    WearableReadingRepository,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Reset engine state between tests to handle in-memory DB
import db.engine as _engine_module


@pytest.fixture(autouse=True)
async def setup_db():
    """Create tables before each test, dispose after."""
    # Reset engine globals for each test
    _engine_module._engine = None
    _engine_module._session_factory = None
    _engine_module.DATABASE_URL = "sqlite+aiosqlite:///:memory:"

    await init_db()
    yield
    await close_db()


# ---------------------------------------------------------------------------
# Engine tests
# ---------------------------------------------------------------------------


class TestEngine:
    async def test_init_creates_tables(self):
        """init_db should create all 26 tables."""
        engine = get_engine()
        async with engine.connect() as conn:
            # SQLite: list tables
            result = await conn.exec_driver_sql(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
            tables = [row[0] for row in result.fetchall()]

        expected = [
            "audit_log",
            "clinical_recommendations",
            "context_analyses",
            "conversation_attachments",
            "conversations",
            "ehr_connections",
            "explainability_reports",
            "guardrail_events",
            "hitl_reviews",
            "knowledge_gap_occurrences",
            "knowledge_gaps",
            "mcp_call_log",
            "ontology_cache",
            "patient_consents",
            "patient_health_records",
            "patients",
            "pipeline_traces",
            "rl_feedback",
            "rl_policy_checkpoints",
            "sessions",
            "system_config",
            "user_api_keys",
            "user_auth_tokens",
            "users",
            "wearable_readings",
            "working_memory_kv",
        ]
        for table in expected:
            assert table in tables, f"Missing table: {table}"

    async def test_session_context_manager(self):
        """get_async_session should yield a working session."""
        async with get_async_session() as session:
            assert session is not None


# ---------------------------------------------------------------------------
# Session Repository tests
# ---------------------------------------------------------------------------


class TestSessionRepository:
    async def test_create_session(self):
        async with get_async_session() as db:
            repo = SessionRepository(db)
            session = await repo.get_or_create(None)
            assert session.id is not None
            assert session.status == "active"
            assert session.message_count == 0

    async def test_get_existing_session(self):
        async with get_async_session() as db:
            repo = SessionRepository(db)
            s1 = await repo.get_or_create("test-session-1")

        async with get_async_session() as db:
            repo = SessionRepository(db)
            s2 = await repo.get_or_create("test-session-1")
            assert s2.id == "test-session-1"
            assert s2.message_count == 1  # incremented

    async def test_end_session(self):
        async with get_async_session() as db:
            repo = SessionRepository(db)
            s = await repo.get_or_create("end-me")
            await db.flush()

        async with get_async_session() as db:
            repo = SessionRepository(db)
            await repo.end_session("end-me")

        async with get_async_session() as db:
            repo = SessionRepository(db)
            s = await repo.get("end-me")
            assert s is not None
            assert s.status == "ended"

    async def test_count_active(self):
        async with get_async_session() as db:
            repo = SessionRepository(db)
            await repo.get_or_create("s1")
            await repo.get_or_create("s2")
            await repo.get_or_create("s3")

        async with get_async_session() as db:
            repo = SessionRepository(db)
            count = await repo.count_active()
            assert count == 3


# ---------------------------------------------------------------------------
# Conversation Repository tests
# ---------------------------------------------------------------------------


class TestConversationRepository:
    async def test_add_message(self):
        async with get_async_session() as db:
            s_repo = SessionRepository(db)
            session = await s_repo.get_or_create("conv-test")

            c_repo = ConversationRepository(db)
            msg = await c_repo.add_message(
                session_id=session.id,
                trace_id=str(uuid.uuid4()),
                role="user",
                content="What is sepsis?",
            )
            assert msg.sequence_num == 1
            assert msg.role == "user"

    async def test_add_exchange(self):
        async with get_async_session() as db:
            s_repo = SessionRepository(db)
            session = await s_repo.get_or_create("exchange-test")

            c_repo = ConversationRepository(db)
            trace_id = str(uuid.uuid4())
            user_msg, assistant_msg = await c_repo.add_exchange(
                session_id=session.id,
                trace_id=trace_id,
                user_query="What is sepsis?",
                assistant_response="Sepsis is a life-threatening condition...",
                confidence=0.85,
                intent="educational",
            )
            assert user_msg.sequence_num == 1
            assert assistant_msg.sequence_num == 2
            assert assistant_msg.confidence == 0.85

    async def test_get_history(self):
        async with get_async_session() as db:
            s_repo = SessionRepository(db)
            session = await s_repo.get_or_create("history-test")

            c_repo = ConversationRepository(db)
            for i in range(5):
                await c_repo.add_message(
                    session_id=session.id,
                    trace_id=str(uuid.uuid4()),
                    role="user" if i % 2 == 0 else "assistant",
                    content=f"Message {i}",
                )

            history = await c_repo.get_history(session.id, limit=3)
            assert len(history) == 3
            # Should be in chronological order (most recent 3)
            assert "Message 2" in history[0].content


# ---------------------------------------------------------------------------
# HITL Review Repository tests
# ---------------------------------------------------------------------------


class TestHITLReviewRepository:
    async def test_create_and_get_pending(self):
        async with get_async_session() as db:
            s_repo = SessionRepository(db)
            session = await s_repo.get_or_create("hitl-test")

            c_repo = ConversationRepository(db)
            msg = await c_repo.add_message(
                session_id=session.id,
                trace_id="trace-hitl-1",
                role="assistant",
                content="Low confidence response",
                confidence=0.3,
            )

            h_repo = HITLReviewRepository(db)
            review = await h_repo.create(
                conversation_id=msg.id,
                trace_id="trace-hitl-1",
                original_query="What is X?",
                original_response="Low confidence response",
                confidence=0.3,
                priority=5,
            )
            assert review.status == "pending"

            pending = await h_repo.get_pending()
            assert len(pending) == 1
            assert pending[0].trace_id == "trace-hitl-1"

    async def test_complete_review(self):
        async with get_async_session() as db:
            s_repo = SessionRepository(db)
            session = await s_repo.get_or_create("hitl-review-test")

            c_repo = ConversationRepository(db)
            msg = await c_repo.add_message(
                session_id=session.id,
                trace_id="trace-review",
                role="assistant",
                content="Needs review",
                confidence=0.2,
            )

            h_repo = HITLReviewRepository(db)
            review = await h_repo.create(
                conversation_id=msg.id,
                trace_id="trace-review",
                original_query="Question?",
                original_response="Needs review",
                confidence=0.2,
            )
            review_id = review.id

        async with get_async_session() as db:
            h_repo = HITLReviewRepository(db)
            await h_repo.complete_review(
                review_id,
                status="approved",
                reviewer_notes="Looks correct",
            )

        async with get_async_session() as db:
            h_repo = HITLReviewRepository(db)
            count = await h_repo.count_pending()
            assert count == 0


# ---------------------------------------------------------------------------
# RL Feedback Repository tests
# ---------------------------------------------------------------------------


class TestRLFeedbackRepository:
    async def test_record_feedback(self):
        async with get_async_session() as db:
            repo = RLFeedbackRepository(db)
            fb = await repo.record_feedback(
                trace_id="trace-rl-1",
                reward=0.8,
                features={"confidence": 0.9, "has_citations": 1.0},
                weights_before={"confidence": 0.0},
                weights_after={"confidence": 0.05},
            )
            assert fb.reward == 0.8

    async def test_save_and_load_checkpoint(self):
        async with get_async_session() as db:
            repo = RLFeedbackRepository(db)
            weights = {"response_length": 0.1, "has_citations": 0.2}
            cp = await repo.save_checkpoint(
                weights=weights,
                bias=0.05,
                baseline=0.6,
                learning_rate=0.01,
                total_feedback=100,
                avg_reward=0.75,
            )
            assert cp.is_active is True

        async with get_async_session() as db:
            repo = RLFeedbackRepository(db)
            loaded = await repo.get_active_checkpoint()
            assert loaded is not None
            assert json.loads(loaded.weights) == weights
            assert loaded.bias == 0.05

    async def test_checkpoint_deactivates_previous(self):
        async with get_async_session() as db:
            repo = RLFeedbackRepository(db)
            cp1 = await repo.save_checkpoint(
                weights={"a": 0.1}, bias=0.0, baseline=0.5,
                learning_rate=0.01, total_feedback=10,
            )

        async with get_async_session() as db:
            repo = RLFeedbackRepository(db)
            cp2 = await repo.save_checkpoint(
                weights={"a": 0.2}, bias=0.1, baseline=0.6,
                learning_rate=0.01, total_feedback=20,
            )

        async with get_async_session() as db:
            repo = RLFeedbackRepository(db)
            active = await repo.get_active_checkpoint()
            assert active is not None
            assert json.loads(active.weights) == {"a": 0.2}


# ---------------------------------------------------------------------------
# Guardrail & MCP Log tests
# ---------------------------------------------------------------------------


class TestAuditLogs:
    async def test_guardrail_event(self):
        async with get_async_session() as db:
            repo = GuardrailEventRepository(db)
            event = await repo.log_event(
                trace_id="trace-guard-1",
                guardrail_type="input",
                action="redact",
                phi_detected=True,
                redacted_fields=["ssn", "name"],
            )
            assert event.phi_detected is True

    async def test_mcp_call_log(self):
        async with get_async_session() as db:
            repo = MCPCallLogRepository(db)
            entry = await repo.log_call(
                trace_id="trace-mcp-1",
                tool_name="icd_snomed_mapping",
                parameters={"icd_code": "I21.0"},
                status="success",
                duration_ms=150,
            )
            assert entry.tool_name == "icd_snomed_mapping"


# ---------------------------------------------------------------------------
# Ontology Cache tests
# ---------------------------------------------------------------------------


class TestOntologyCache:
    async def test_upsert_and_lookup(self):
        async with get_async_session() as db:
            repo = OntologyCacheRepository(db)
            entry = await repo.upsert(
                source_system="icd10",
                source_code="I21.0",
                target_system="snomed_ct",
                target_code="22298006",
                description="Acute myocardial infarction",
                mapping_type="exact",
            )
            assert entry.source_code == "I21.0"

        async with get_async_session() as db:
            repo = OntologyCacheRepository(db)
            results = await repo.lookup("icd10", "I21.0")
            assert len(results) == 1
            assert results[0].target_code == "22298006"


# ---------------------------------------------------------------------------
# Pipeline Trace tests
# ---------------------------------------------------------------------------


class TestPipelineTrace:
    async def test_log_batch(self):
        async with get_async_session() as db:
            s_repo = SessionRepository(db)
            session = await s_repo.get_or_create("trace-test")

            c_repo = ConversationRepository(db)
            msg = await c_repo.add_message(
                session_id=session.id,
                trace_id="trace-pipe-1",
                role="assistant",
                content="Response",
            )

            t_repo = PipelineTraceRepository(db)
            nodes = [
                {"node_name": "input_guard", "status": "completed"},
                {"node_name": "context_retrieval", "status": "completed"},
                {"node_name": "synthesis", "status": "completed"},
            ]
            traces = await t_repo.log_batch(msg.id, "trace-pipe-1", nodes)
            assert len(traces) == 3
            assert traces[0].node_name == "input_guard"
            assert traces[2].node_order == 2


# ---------------------------------------------------------------------------
# Patient Repository tests
# ---------------------------------------------------------------------------


class TestPatientRepository:
    async def test_get_or_create(self):
        async with get_async_session() as db:
            repo = PatientRepository(db)
            p1 = await repo.get_or_create("patient-123")
            assert p1.external_id == "patient-123"

        async with get_async_session() as db:
            repo = PatientRepository(db)
            p2 = await repo.get_or_create("patient-123")
            assert p2.id == p1.id  # Same patient, not duplicated

    async def test_soft_delete(self):
        async with get_async_session() as db:
            repo = PatientRepository(db)
            p = await repo.get_or_create("del-patient")
            pid = p.id

        async with get_async_session() as db:
            repo = PatientRepository(db)
            await repo.soft_delete(pid)

        async with get_async_session() as db:
            repo = PatientRepository(db)
            p = await repo.get_by_external_id("del-patient")
            assert p is not None
            assert p.is_deleted is True

    async def test_search(self):
        async with get_async_session() as db:
            repo = PatientRepository(db)
            p = await repo.get_or_create("search-patient-xyz")

        async with get_async_session() as db:
            repo = PatientRepository(db)
            results = await repo.search("search-patient")
            assert len(results) >= 1


# ---------------------------------------------------------------------------
# User Repository tests
# ---------------------------------------------------------------------------


class TestUserRepository:
    async def test_create_and_get(self):
        async with get_async_session() as db:
            repo = UserRepository(db)
            user = await repo.create(
                email="test@example.com",
                display_name="Dr. Test",
                password_hash="hashed_pw",
                role="clinician",
            )
            assert user.id is not None
            assert user.email == "test@example.com"
            uid = user.id

        async with get_async_session() as db:
            repo = UserRepository(db)
            u = await repo.get(uid)
            assert u is not None
            assert u.display_name == "Dr. Test"

    async def test_get_by_email(self):
        async with get_async_session() as db:
            repo = UserRepository(db)
            await repo.create(email="find@me.com", display_name="Finder")

        async with get_async_session() as db:
            repo = UserRepository(db)
            u = await repo.get_by_email("find@me.com")
            assert u is not None
            assert u.display_name == "Finder"

    async def test_record_login(self):
        async with get_async_session() as db:
            repo = UserRepository(db)
            user = await repo.create(email="login@test.com", display_name="Login")
            uid = user.id

        async with get_async_session() as db:
            repo = UserRepository(db)
            await repo.record_login(uid)

        async with get_async_session() as db:
            repo = UserRepository(db)
            u = await repo.get(uid)
            assert u.last_login_at is not None
            assert u.failed_login_count == 0

    async def test_failed_login_and_lock(self):
        async with get_async_session() as db:
            repo = UserRepository(db)
            user = await repo.create(email="lock@test.com", display_name="Lockable")
            uid = user.id

        async with get_async_session() as db:
            repo = UserRepository(db)
            count = await repo.record_failed_login(uid)
            assert count == 1

        async with get_async_session() as db:
            repo = UserRepository(db)
            from datetime import timedelta
            await repo.lock_user(uid, datetime.now(timezone.utc) + timedelta(hours=1))

        async with get_async_session() as db:
            repo = UserRepository(db)
            u = await repo.get(uid)
            assert u.locked_until is not None


# ---------------------------------------------------------------------------
# User API Key Repository tests
# ---------------------------------------------------------------------------


class TestUserAPIKeyRepository:
    async def test_create_and_lookup(self):
        async with get_async_session() as db:
            u_repo = UserRepository(db)
            user = await u_repo.create(email="apikey@test.com", display_name="API")
            uid = user.id

        async with get_async_session() as db:
            repo = UserAPIKeyRepository(db)
            key = await repo.create(
                user_id=uid,
                key_hash="abc123def456",
                key_prefix="med_",
                label="test key",
            )
            assert key.is_active is True

        async with get_async_session() as db:
            repo = UserAPIKeyRepository(db)
            found = await repo.get_by_hash("abc123def456")
            assert found is not None
            assert found.label == "test key"

    async def test_revoke(self):
        async with get_async_session() as db:
            u_repo = UserRepository(db)
            user = await u_repo.create(email="revoke@test.com", display_name="Revoker")
            uid = user.id

        async with get_async_session() as db:
            repo = UserAPIKeyRepository(db)
            key = await repo.create(user_id=uid, key_hash="revoke_hash", key_prefix="rev_")
            kid = key.id

        async with get_async_session() as db:
            repo = UserAPIKeyRepository(db)
            await repo.revoke(kid)

        async with get_async_session() as db:
            repo = UserAPIKeyRepository(db)
            found = await repo.get_by_hash("revoke_hash")
            assert found is None  # Revoked keys not returned


# ---------------------------------------------------------------------------
# User Auth Token Repository tests
# ---------------------------------------------------------------------------


class TestUserAuthTokenRepository:
    async def test_create_and_validate(self):
        from datetime import timedelta

        async with get_async_session() as db:
            u_repo = UserRepository(db)
            user = await u_repo.create(email="token@test.com", display_name="Token")
            uid = user.id

        async with get_async_session() as db:
            repo = UserAuthTokenRepository(db)
            token = await repo.create(
                user_id=uid,
                token_hash="token_hash_123",
                expires_at=datetime.now(timezone.utc) + timedelta(days=7),
                ip_address="192.168.1.1",
            )
            assert token.is_revoked is False

        async with get_async_session() as db:
            repo = UserAuthTokenRepository(db)
            found = await repo.get_by_hash("token_hash_123")
            assert found is not None
            assert found.ip_address == "192.168.1.1"

    async def test_revoke_all_for_user(self):
        from datetime import timedelta

        async with get_async_session() as db:
            u_repo = UserRepository(db)
            user = await u_repo.create(email="revokeall@test.com", display_name="RevokeAll")
            uid = user.id

        async with get_async_session() as db:
            repo = UserAuthTokenRepository(db)
            for i in range(3):
                await repo.create(
                    user_id=uid,
                    token_hash=f"bulk_hash_{i}",
                    expires_at=datetime.now(timezone.utc) + timedelta(days=7),
                )

        async with get_async_session() as db:
            repo = UserAuthTokenRepository(db)
            revoked = await repo.revoke_all_for_user(uid)
            assert revoked == 3


# ---------------------------------------------------------------------------
# Patient Consent Repository tests
# ---------------------------------------------------------------------------


class TestPatientConsentRepository:
    async def test_grant_and_check(self):
        async with get_async_session() as db:
            p_repo = PatientRepository(db)
            patient = await p_repo.get_or_create("consent-patient")
            pid = patient.id

        async with get_async_session() as db:
            repo = PatientConsentRepository(db)
            await repo.grant(pid, "data_sharing", purpose="Clinical AI")

        async with get_async_session() as db:
            repo = PatientConsentRepository(db)
            assert await repo.is_granted(pid, "data_sharing") is True
            assert await repo.is_granted(pid, "research") is False

    async def test_grant_then_revoke(self):
        async with get_async_session() as db:
            p_repo = PatientRepository(db)
            patient = await p_repo.get_or_create("consent-revoke")
            pid = patient.id

        async with get_async_session() as db:
            repo = PatientConsentRepository(db)
            await repo.grant(pid, "ai_processing")

        async with get_async_session() as db:
            repo = PatientConsentRepository(db)
            await repo.revoke(pid, "ai_processing")

        async with get_async_session() as db:
            repo = PatientConsentRepository(db)
            assert await repo.is_granted(pid, "ai_processing") is False

    async def test_consent_history(self):
        async with get_async_session() as db:
            p_repo = PatientRepository(db)
            patient = await p_repo.get_or_create("consent-history")
            pid = patient.id

        async with get_async_session() as db:
            repo = PatientConsentRepository(db)
            await repo.grant(pid, "treatment")
            await repo.revoke(pid, "treatment")
            await repo.grant(pid, "treatment")
            history = await repo.get_history(pid, consent_type="treatment")
            assert len(history) == 3


# ---------------------------------------------------------------------------
# Health Record Repository tests
# ---------------------------------------------------------------------------


class TestPatientHealthRecordRepository:
    async def test_create_and_query(self):
        async with get_async_session() as db:
            p_repo = PatientRepository(db)
            patient = await p_repo.get_or_create("health-record-patient")
            pid = patient.id

        async with get_async_session() as db:
            repo = PatientHealthRecordRepository(db)
            rec = await repo.create(
                patient_id=pid,
                record_type="diagnosis",
                summary="Type 2 Diabetes Mellitus",
                coded_diagnosis="E11.9",
            )
            assert rec.record_type == "diagnosis"

        async with get_async_session() as db:
            repo = PatientHealthRecordRepository(db)
            records = await repo.get_for_patient(pid, record_type="diagnosis")
            assert len(records) == 1
            assert records[0].coded_diagnosis == "E11.9"


# ---------------------------------------------------------------------------
# Conversation Attachment Repository tests
# ---------------------------------------------------------------------------


class TestConversationAttachmentRepository:
    async def test_create_attachment(self):
        async with get_async_session() as db:
            s_repo = SessionRepository(db)
            session = await s_repo.get_or_create("attach-test")
            c_repo = ConversationRepository(db)
            msg = await c_repo.add_message(
                session_id=session.id,
                trace_id=str(uuid.uuid4()),
                role="user",
                content="See attached ECG",
            )
            mid = msg.id

        async with get_async_session() as db:
            repo = ConversationAttachmentRepository(db)
            att = await repo.create(
                conversation_id=mid,
                file_type="image",
                mime_type="image/png",
                file_name="ecg.png",
                file_size_bytes=4096,
                storage_path="/uploads/ecg.png",
                checksum_sha256="a" * 64,
            )
            assert att.processing_status == "pending"

        async with get_async_session() as db:
            repo = ConversationAttachmentRepository(db)
            await repo.update_processing(att.id, "completed", "Normal sinus rhythm")
            attachments = await repo.get_for_conversation(mid)
            assert len(attachments) == 1
            assert attachments[0].processing_status == "completed"


# ---------------------------------------------------------------------------
# Wearable Reading Repository tests
# ---------------------------------------------------------------------------


class TestWearableReadingRepository:
    async def test_create_and_query(self):
        async with get_async_session() as db:
            p_repo = PatientRepository(db)
            patient = await p_repo.get_or_create("wearable-patient")
            pid = patient.id

        async with get_async_session() as db:
            repo = WearableReadingRepository(db)
            reading = await repo.create(
                patient_id=pid,
                reading_type="hrv",
                recorded_at=datetime.now(timezone.utc),
                mean_hr_bpm=72.5,
                sdnn_ms=45.2,
                rmssd_ms=38.1,
                stress_index=0.35,
                interpretation="Normal HRV pattern",
            )
            assert reading.mean_hr_bpm == 72.5

        async with get_async_session() as db:
            repo = WearableReadingRepository(db)
            readings = await repo.get_for_patient(pid, reading_type="hrv")
            assert len(readings) == 1

    async def test_get_abnormal(self):
        async with get_async_session() as db:
            p_repo = PatientRepository(db)
            patient = await p_repo.get_or_create("abnormal-patient")
            pid = patient.id

        async with get_async_session() as db:
            repo = WearableReadingRepository(db)
            await repo.create(
                patient_id=pid,
                reading_type="hrv",
                recorded_at=datetime.now(timezone.utc),
                mean_hr_bpm=135.0,  # Abnormally high
                stress_index=0.85,
            )

        async with get_async_session() as db:
            repo = WearableReadingRepository(db)
            abnormal = await repo.get_abnormal()
            assert len(abnormal) >= 1


# ---------------------------------------------------------------------------
# Explainability Report Repository tests
# ---------------------------------------------------------------------------


class TestExplainabilityReportRepository:
    async def test_create_and_query(self):
        async with get_async_session() as db:
            s_repo = SessionRepository(db)
            session = await s_repo.get_or_create("explain-test")
            c_repo = ConversationRepository(db)
            msg = await c_repo.add_message(
                session_id=session.id,
                trace_id="trace-explain-1",
                role="assistant",
                content="Response with explanation",
            )
            mid = msg.id

        async with get_async_session() as db:
            repo = ExplainabilityReportRepository(db)
            report = await repo.create(
                conversation_id=mid,
                trace_id="trace-explain-1",
                overall_confidence=0.87,
                reasoning_chain='["Step 1: Extracted symptoms", "Step 2: Matched conditions"]',
            )
            assert report.overall_confidence == 0.87

        async with get_async_session() as db:
            repo = ExplainabilityReportRepository(db)
            found = await repo.get_by_trace("trace-explain-1")
            assert found is not None
            assert found.overall_confidence == 0.87

    async def test_low_confidence_query(self):
        async with get_async_session() as db:
            s_repo = SessionRepository(db)
            session = await s_repo.get_or_create("low-conf-test")
            c_repo = ConversationRepository(db)
            msg = await c_repo.add_message(
                session_id=session.id,
                trace_id="trace-lowconf",
                role="assistant",
                content="Uncertain response",
            )
            repo = ExplainabilityReportRepository(db)
            await repo.create(
                conversation_id=msg.id,
                trace_id="trace-lowconf",
                overall_confidence=0.35,
            )

        async with get_async_session() as db:
            repo = ExplainabilityReportRepository(db)
            low = await repo.get_low_confidence(threshold=0.5)
            assert len(low) >= 1


# ---------------------------------------------------------------------------
# Clinical Recommendation Repository tests
# ---------------------------------------------------------------------------


class TestClinicalRecommendationRepository:
    async def test_create_batch(self):
        async with get_async_session() as db:
            s_repo = SessionRepository(db)
            session = await s_repo.get_or_create("rec-test")
            c_repo = ConversationRepository(db)
            msg = await c_repo.add_message(
                session_id=session.id,
                trace_id="trace-rec-1",
                role="assistant",
                content="Recommendations generated",
            )
            mid = msg.id

        async with get_async_session() as db:
            repo = ClinicalRecommendationRepository(db)
            recs = await repo.create_batch(
                conversation_id=mid,
                trace_id="trace-rec-1",
                recommendations=[
                    {"category": "screening", "title": "HbA1c Test", "description": "Screen for diabetes", "priority": "high", "confidence": 0.9},
                    {"category": "lifestyle", "title": "Exercise", "description": "30 min walk daily", "priority": "routine", "confidence": 0.95},
                ],
            )
            assert len(recs) == 2

        async with get_async_session() as db:
            repo = ClinicalRecommendationRepository(db)
            fetched = await repo.get_for_conversation(mid)
            assert len(fetched) == 2

    async def test_mark_acted_upon(self):
        async with get_async_session() as db:
            s_repo = SessionRepository(db)
            session = await s_repo.get_or_create("act-test")
            c_repo = ConversationRepository(db)
            msg = await c_repo.add_message(
                session_id=session.id,
                trace_id="trace-act",
                role="assistant",
                content="Acting on recs",
            )
            repo = ClinicalRecommendationRepository(db)
            recs = await repo.create_batch(
                conversation_id=msg.id,
                trace_id="trace-act",
                recommendations=[
                    {"category": "treatment", "title": "Metformin", "description": "Start metformin 500mg", "priority": "high", "confidence": 0.88},
                ],
            )
            rid = recs[0].id

        async with get_async_session() as db:
            repo = ClinicalRecommendationRepository(db)
            await repo.mark_acted_upon(rid, True)

        async with get_async_session() as db:
            repo = ClinicalRecommendationRepository(db)
            from sqlalchemy import select
            from db.models import ClinicalRecommendation
            result = await db.execute(select(ClinicalRecommendation).where(ClinicalRecommendation.id == rid))
            r = result.scalar_one()
            assert r.was_acted_upon is True


# ---------------------------------------------------------------------------
# Context Analysis Repository tests
# ---------------------------------------------------------------------------


class TestContextAnalysisRepository:
    async def test_create_and_query(self):
        async with get_async_session() as db:
            s_repo = SessionRepository(db)
            session = await s_repo.get_or_create("ctx-test")
            c_repo = ConversationRepository(db)
            msg = await c_repo.add_message(
                session_id=session.id,
                trace_id="trace-ctx-1",
                role="assistant",
                content="Context analysis result",
            )
            mid = msg.id

        async with get_async_session() as db:
            repo = ContextAnalysisRepository(db)
            analysis = await repo.create(
                conversation_id=mid,
                trace_id="trace-ctx-1",
                clinical_urgency="urgent",
                symptom_count=3,
                symptoms_extracted='["chest pain", "shortness of breath", "sweating"]',
            )
            assert analysis.clinical_urgency == "urgent"

        async with get_async_session() as db:
            repo = ContextAnalysisRepository(db)
            found = await repo.get_by_trace("trace-ctx-1")
            assert found is not None
            assert found.symptom_count == 3

    async def test_get_urgent(self):
        async with get_async_session() as db:
            s_repo = SessionRepository(db)
            session = await s_repo.get_or_create("urgent-test")
            c_repo = ConversationRepository(db)
            msg = await c_repo.add_message(
                session_id=session.id,
                trace_id="trace-urgent",
                role="assistant",
                content="Emergency case",
            )
            repo = ContextAnalysisRepository(db)
            await repo.create(
                conversation_id=msg.id,
                trace_id="trace-urgent",
                clinical_urgency="emergency",
                symptom_count=5,
            )

        async with get_async_session() as db:
            repo = ContextAnalysisRepository(db)
            urgent = await repo.get_urgent()
            assert len(urgent) >= 1


# ---------------------------------------------------------------------------
# Knowledge Gap Repository tests
# ---------------------------------------------------------------------------


class TestKnowledgeGapRepository:
    async def test_upsert_new(self):
        async with get_async_session() as db:
            repo = KnowledgeGapRepository(db)
            gap = await repo.upsert(
                domain="cardiology",
                topic="atrial_fibrillation_ablation",
                confidence=0.45,
                severity="high",
            )
            assert gap.domain == "cardiology"
            assert gap.occurrence_count == 1

    async def test_upsert_increments(self):
        async with get_async_session() as db:
            repo = KnowledgeGapRepository(db)
            await repo.upsert(domain="oncology", topic="immunotherapy", confidence=0.5)

        async with get_async_session() as db:
            repo = KnowledgeGapRepository(db)
            gap = await repo.upsert(domain="oncology", topic="immunotherapy", confidence=0.4)
            assert gap.occurrence_count == 2

    async def test_resolve(self):
        async with get_async_session() as db:
            repo = KnowledgeGapRepository(db)
            gap = await repo.upsert(domain="neurology", topic="tms_therapy", confidence=0.3)
            gid = gap.id

        async with get_async_session() as db:
            repo = KnowledgeGapRepository(db)
            await repo.resolve(gid)

        async with get_async_session() as db:
            repo = KnowledgeGapRepository(db)
            unresolved = await repo.get_unresolved()
            ids = [g.id for g in unresolved]
            assert gid not in ids

    async def test_domain_stats(self):
        async with get_async_session() as db:
            repo = KnowledgeGapRepository(db)
            await repo.upsert(domain="dermatology", topic="melanoma_staging", confidence=0.6)
            await repo.upsert(domain="dermatology", topic="psoriasis_biologics", confidence=0.4)
            stats = await repo.get_domain_stats()
            derm = [s for s in stats if s["domain"] == "dermatology"]
            assert len(derm) == 1
            assert derm[0]["gap_count"] == 2


# ---------------------------------------------------------------------------
# Audit Log Repository tests
# ---------------------------------------------------------------------------


class TestAuditLogRepository:
    async def test_log_event(self):
        async with get_async_session() as db:
            repo = AuditLogRepository(db)
            entry = await repo.log(
                action="login",
                resource_type="auth",
                ip_address="10.0.0.1",
                outcome="success",
            )
            assert entry.action == "login"

    async def test_get_denied(self):
        async with get_async_session() as db:
            repo = AuditLogRepository(db)
            await repo.log(
                action="access_patient_data",
                resource_type="patient",
                resource_id="p123",
                outcome="denied",
                ip_address="10.0.0.2",
            )

        async with get_async_session() as db:
            repo = AuditLogRepository(db)
            denied = await repo.get_denied()
            assert len(denied) >= 1
            assert denied[0].outcome == "denied"


# ---------------------------------------------------------------------------
# EHR Connection Repository tests
# ---------------------------------------------------------------------------


class TestEHRConnectionRepository:
    async def test_create_and_get_active(self):
        async with get_async_session() as db:
            repo = EHRConnectionRepository(db)
            conn = await repo.create(
                name="Hospital FHIR",
                base_url="https://fhir.hospital.example.com/r4",
                auth_type="bearer",
            )
            assert conn.is_active is True

        async with get_async_session() as db:
            repo = EHRConnectionRepository(db)
            active = await repo.get_active()
            assert len(active) >= 1

    async def test_deactivate(self):
        async with get_async_session() as db:
            repo = EHRConnectionRepository(db)
            conn = await repo.create(
                name="Old FHIR",
                base_url="https://old.fhir.example.com",
            )
            cid = conn.id

        async with get_async_session() as db:
            repo = EHRConnectionRepository(db)
            await repo.deactivate(cid)

        async with get_async_session() as db:
            repo = EHRConnectionRepository(db)
            from sqlalchemy import select
            from db.models import EHRConnection
            result = await db.execute(select(EHRConnection).where(EHRConnection.id == cid))
            c = result.scalar_one()
            assert c.is_active is False