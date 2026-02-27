"""
Repository layer — data access objects for all database entities.

Each repository provides CRUD + domain-specific queries, encapsulating
all SQL logic behind clean async methods.

Usage::

    from db.repositories import SessionRepository, ConversationRepository
    async with get_async_session() as db:
        repo = SessionRepository(db)
        session = await repo.get_or_create("session-uuid", patient_id="p1")
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Sequence

import structlog
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import (
    AuditLog,
    ClinicalRecommendation,
    ContextAnalysis,
    Conversation,
    ConversationAttachment,
    EHRConnection,
    ExplainabilityReport,
    GuardrailEvent,
    HITLReview,
    KnowledgeGap,
    KnowledgeGapOccurrence,
    MCPCallLog,
    OntologyCache,
    Patient,
    PatientConsent,
    PatientHealthRecord,
    PipelineTrace,
    RLFeedback,
    RLPolicyCheckpoint,
    Session,
    User,
    UserAPIKey,
    UserAuthToken,
    WearableReading,
    WorkingMemoryKV,
)

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Base Repository
# ---------------------------------------------------------------------------


class BaseRepository:
    """Base repository with shared session reference."""

    def __init__(self, session: AsyncSession) -> None:
        self.db = session


# ---------------------------------------------------------------------------
# Session Repository
# ---------------------------------------------------------------------------


class SessionRepository(BaseRepository):
    """CRUD + domain queries for sessions."""

    async def get(self, session_id: str) -> Session | None:
        result = await self.db.execute(
            select(Session).where(Session.id == session_id)
        )
        return result.scalar_one_or_none()

    async def get_or_create(
        self,
        session_id: str | None,
        *,
        patient_id: str | None = None,
        user_id: str | None = None,
    ) -> Session:
        """Return existing session or create a new one."""
        if session_id:
            existing = await self.get(session_id)
            if existing:
                existing.last_active_at = datetime.now(timezone.utc)
                existing.message_count += 1
                return existing

        sid = session_id or str(uuid.uuid4())
        session = Session(
            id=sid,
            user_id=user_id,
            patient_id=patient_id,
            status="active",
        )
        self.db.add(session)
        await self.db.flush()
        return session

    async def end_session(self, session_id: str) -> None:
        await self.db.execute(
            update(Session)
            .where(Session.id == session_id)
            .values(status="ended", ended_at=datetime.now(timezone.utc))
        )

    async def expire_stale(self, ttl_hours: int = 24) -> int:
        """Expire sessions older than TTL. Returns count expired."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=ttl_hours)
        result = await self.db.execute(
            update(Session)
            .where(Session.status == "active", Session.last_active_at < cutoff)
            .values(status="expired")
        )
        return result.rowcount  # type: ignore[return-value]

    async def list_active(self, limit: int = 100) -> Sequence[Session]:
        result = await self.db.execute(
            select(Session)
            .where(Session.status == "active")
            .order_by(Session.last_active_at.desc())
            .limit(limit)
        )
        return result.scalars().all()

    async def count_active(self) -> int:
        result = await self.db.execute(
            select(func.count()).select_from(Session).where(Session.status == "active")
        )
        return result.scalar_one()


# ---------------------------------------------------------------------------
# Conversation Repository
# ---------------------------------------------------------------------------


class ConversationRepository(BaseRepository):
    """CRUD + domain queries for conversation messages."""

    async def add_message(
        self,
        session_id: str,
        trace_id: str,
        role: str,
        content: str,
        *,
        sequence_num: int | None = None,
        intent: str | None = None,
        confidence: float | None = None,
        raw_query: str | None = None,
        anonymized: bool = False,
        metadata: dict | None = None,
    ) -> Conversation:
        """Insert a single message into a session."""
        if sequence_num is None:
            # Auto-calculate sequence number
            result = await self.db.execute(
                select(func.coalesce(func.max(Conversation.sequence_num), 0))
                .where(Conversation.session_id == session_id)
            )
            sequence_num = result.scalar_one() + 1

        msg = Conversation(
            session_id=session_id,
            trace_id=trace_id,
            sequence_num=sequence_num,
            role=role,
            content=content,
            intent=intent,
            confidence=confidence,
            raw_query=raw_query,
            anonymized=anonymized,
            metadata_=json.dumps(metadata) if metadata else None,
        )
        self.db.add(msg)
        await self.db.flush()
        return msg

    async def add_exchange(
        self,
        session_id: str,
        trace_id: str,
        user_query: str,
        assistant_response: str,
        *,
        intent: str | None = None,
        confidence: float | None = None,
        raw_query: str | None = None,
        metadata: dict | None = None,
    ) -> tuple[Conversation, Conversation]:
        """Insert a user+assistant message pair atomically."""
        user_msg = await self.add_message(
            session_id=session_id,
            trace_id=trace_id,
            role="user",
            content=user_query,
            raw_query=raw_query,
            anonymized=raw_query is not None and raw_query != user_query,
        )
        assistant_msg = await self.add_message(
            session_id=session_id,
            trace_id=trace_id,
            role="assistant",
            content=assistant_response,
            intent=intent,
            confidence=confidence,
            metadata=metadata,
        )
        return user_msg, assistant_msg

    async def get_history(
        self,
        session_id: str,
        *,
        limit: int = 50,
    ) -> Sequence[Conversation]:
        """Return the most recent messages for a session, ordered by sequence."""
        result = await self.db.execute(
            select(Conversation)
            .where(Conversation.session_id == session_id)
            .order_by(Conversation.sequence_num.desc())
            .limit(limit)
        )
        messages = list(result.scalars().all())
        messages.reverse()  # Return in chronological order
        return messages

    async def get_by_trace(self, trace_id: str) -> Sequence[Conversation]:
        result = await self.db.execute(
            select(Conversation)
            .where(Conversation.trace_id == trace_id)
            .order_by(Conversation.sequence_num)
        )
        return result.scalars().all()

    async def get_patient_history(
        self,
        patient_id: str,
        *,
        limit: int = 50,
    ) -> Sequence[Conversation]:
        """Return recent messages across all sessions for a patient."""
        result = await self.db.execute(
            select(Conversation)
            .join(Session, Conversation.session_id == Session.id)
            .where(Session.patient_id == patient_id)
            .order_by(Conversation.created_at.desc())
            .limit(limit)
        )
        messages = list(result.scalars().all())
        messages.reverse()
        return messages


# ---------------------------------------------------------------------------
# Pipeline Trace Repository
# ---------------------------------------------------------------------------


class PipelineTraceRepository(BaseRepository):
    """CRUD for pipeline execution traces."""

    async def log_node(
        self,
        conversation_id: str,
        trace_id: str,
        node_name: str,
        node_order: int,
        started_at: datetime,
        *,
        finished_at: datetime | None = None,
        duration_ms: int | None = None,
        status: str = "completed",
        input_hash: str | None = None,
        output_summary: str | None = None,
        error_message: str | None = None,
        metadata: dict | None = None,
    ) -> PipelineTrace:
        trace = PipelineTrace(
            conversation_id=conversation_id,
            trace_id=trace_id,
            node_name=node_name,
            node_order=node_order,
            started_at=started_at,
            finished_at=finished_at,
            duration_ms=duration_ms,
            status=status,
            input_hash=input_hash,
            output_summary=output_summary,
            error_message=error_message,
            metadata_=json.dumps(metadata) if metadata else None,
        )
        self.db.add(trace)
        await self.db.flush()
        return trace

    async def log_batch(
        self,
        conversation_id: str,
        trace_id: str,
        nodes: list[dict[str, Any]],
    ) -> list[PipelineTrace]:
        """Batch-insert multiple node traces at once."""
        traces = []
        for i, node in enumerate(nodes):
            t = PipelineTrace(
                conversation_id=conversation_id,
                trace_id=trace_id,
                node_name=node["node_name"],
                node_order=i,
                started_at=node.get("started_at", datetime.now(timezone.utc)),
                finished_at=node.get("finished_at"),
                duration_ms=node.get("duration_ms"),
                status=node.get("status", "completed"),
                error_message=node.get("error_message"),
            )
            self.db.add(t)
            traces.append(t)
        await self.db.flush()
        return traces

    async def get_by_trace(self, trace_id: str) -> Sequence[PipelineTrace]:
        result = await self.db.execute(
            select(PipelineTrace)
            .where(PipelineTrace.trace_id == trace_id)
            .order_by(PipelineTrace.node_order)
        )
        return result.scalars().all()

    async def get_failures(
        self, since: datetime | None = None, limit: int = 100
    ) -> Sequence[PipelineTrace]:
        stmt = select(PipelineTrace).where(PipelineTrace.status == "failed")
        if since:
            stmt = stmt.where(PipelineTrace.started_at >= since)
        result = await self.db.execute(
            stmt.order_by(PipelineTrace.started_at.desc()).limit(limit)
        )
        return result.scalars().all()


# ---------------------------------------------------------------------------
# HITL Review Repository
# ---------------------------------------------------------------------------


class HITLReviewRepository(BaseRepository):
    """CRUD for human-in-the-loop reviews."""

    async def create(
        self,
        conversation_id: str,
        trace_id: str,
        original_query: str,
        original_response: str,
        confidence: float,
        *,
        priority: int = 0,
        expires_at: datetime | None = None,
    ) -> HITLReview:
        review = HITLReview(
            conversation_id=conversation_id,
            trace_id=trace_id,
            original_query=original_query,
            original_response=original_response,
            confidence=confidence,
            priority=priority,
            expires_at=expires_at,
        )
        self.db.add(review)
        await self.db.flush()
        return review

    async def get_pending(self, limit: int = 50) -> Sequence[HITLReview]:
        result = await self.db.execute(
            select(HITLReview)
            .where(HITLReview.status.in_(["pending", "assigned"]))
            .order_by(HITLReview.priority.desc(), HITLReview.created_at)
            .limit(limit)
        )
        return result.scalars().all()

    async def assign(self, review_id: str, user_id: str) -> None:
        await self.db.execute(
            update(HITLReview)
            .where(HITLReview.id == review_id)
            .values(status="assigned", assigned_to=user_id)
        )

    async def complete_review(
        self,
        review_id: str,
        status: str,
        *,
        reviewer_notes: str | None = None,
        corrected_response: str | None = None,
    ) -> None:
        await self.db.execute(
            update(HITLReview)
            .where(HITLReview.id == review_id)
            .values(
                status=status,
                reviewer_notes=reviewer_notes,
                corrected_response=corrected_response,
                reviewed_at=datetime.now(timezone.utc),
            )
        )

    async def get_by_trace(self, trace_id: str) -> HITLReview | None:
        result = await self.db.execute(
            select(HITLReview).where(HITLReview.trace_id == trace_id)
        )
        return result.scalar_one_or_none()

    async def expire_stale(self, hours: int = 48) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        result = await self.db.execute(
            update(HITLReview)
            .where(
                HITLReview.status == "pending",
                HITLReview.created_at < cutoff,
            )
            .values(status="expired")
        )
        return result.rowcount  # type: ignore[return-value]

    async def count_pending(self) -> int:
        result = await self.db.execute(
            select(func.count())
            .select_from(HITLReview)
            .where(HITLReview.status == "pending")
        )
        return result.scalar_one()


# ---------------------------------------------------------------------------
# RL Feedback Repository
# ---------------------------------------------------------------------------


class RLFeedbackRepository(BaseRepository):
    """CRUD for RL feedback and policy checkpoints."""

    async def record_feedback(
        self,
        trace_id: str,
        reward: float,
        *,
        conversation_id: str | None = None,
        reviewer_id: str | None = None,
        advantage: float | None = None,
        features: dict | None = None,
        weights_before: dict | None = None,
        weights_after: dict | None = None,
        comment: str | None = None,
    ) -> RLFeedback:
        fb = RLFeedback(
            trace_id=trace_id,
            reward=reward,
            conversation_id=conversation_id,
            reviewer_id=reviewer_id,
            advantage=advantage,
            features=json.dumps(features) if features else None,
            weights_before=json.dumps(weights_before) if weights_before else None,
            weights_after=json.dumps(weights_after) if weights_after else None,
            comment=comment,
        )
        self.db.add(fb)
        await self.db.flush()
        return fb

    async def get_active_checkpoint(self) -> RLPolicyCheckpoint | None:
        result = await self.db.execute(
            select(RLPolicyCheckpoint)
            .where(RLPolicyCheckpoint.is_active == True)  # noqa: E712
        )
        return result.scalar_one_or_none()

    async def save_checkpoint(
        self,
        weights: dict,
        bias: float,
        baseline: float,
        learning_rate: float,
        total_feedback: int,
        avg_reward: float | None = None,
        checkpoint_name: str | None = None,
    ) -> RLPolicyCheckpoint:
        """Save a new checkpoint and deactivate the previous one."""
        # Deactivate current active
        await self.db.execute(
            update(RLPolicyCheckpoint)
            .where(RLPolicyCheckpoint.is_active == True)  # noqa: E712
            .values(is_active=False)
        )

        cp = RLPolicyCheckpoint(
            checkpoint_name=checkpoint_name or f"auto_{datetime.now(timezone.utc).isoformat()}",
            weights=json.dumps(weights),
            bias=bias,
            baseline=baseline,
            learning_rate=learning_rate,
            total_feedback=total_feedback,
            avg_reward=avg_reward,
            is_active=True,
        )
        self.db.add(cp)
        await self.db.flush()
        return cp

    async def get_avg_reward(self, days: int = 7) -> float:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        result = await self.db.execute(
            select(func.avg(RLFeedback.reward))
            .where(RLFeedback.created_at >= cutoff)
        )
        return result.scalar_one() or 0.0

    async def feedback_count(self) -> int:
        result = await self.db.execute(
            select(func.count()).select_from(RLFeedback)
        )
        return result.scalar_one()


# ---------------------------------------------------------------------------
# Guardrail Event Repository
# ---------------------------------------------------------------------------


class GuardrailEventRepository(BaseRepository):
    """CRUD for guardrail audit events."""

    async def log_event(
        self,
        trace_id: str,
        guardrail_type: str,
        action: str,
        *,
        reason: str | None = None,
        original_hash: str | None = None,
        redacted_fields: list[str] | None = None,
        phi_detected: bool = False,
    ) -> GuardrailEvent:
        event = GuardrailEvent(
            trace_id=trace_id,
            guardrail_type=guardrail_type,
            action=action,
            reason=reason,
            original_hash=original_hash,
            redacted_fields=json.dumps(redacted_fields) if redacted_fields else None,
            phi_detected=phi_detected,
        )
        self.db.add(event)
        await self.db.flush()
        return event

    async def get_blocks(
        self, since: datetime | None = None, limit: int = 100
    ) -> Sequence[GuardrailEvent]:
        stmt = select(GuardrailEvent).where(
            GuardrailEvent.action.in_(["block", "flag"])
        )
        if since:
            stmt = stmt.where(GuardrailEvent.created_at >= since)
        result = await self.db.execute(
            stmt.order_by(GuardrailEvent.created_at.desc()).limit(limit)
        )
        return result.scalars().all()


# ---------------------------------------------------------------------------
# MCP Call Log Repository
# ---------------------------------------------------------------------------


class MCPCallLogRepository(BaseRepository):
    """CRUD for MCP tool invocation audit log."""

    async def log_call(
        self,
        trace_id: str,
        tool_name: str,
        parameters: dict | None = None,
        *,
        response: dict | None = None,
        status: str = "success",
        duration_ms: int | None = None,
        error_message: str | None = None,
    ) -> MCPCallLog:
        entry = MCPCallLog(
            trace_id=trace_id,
            tool_name=tool_name,
            parameters=json.dumps(parameters) if parameters else None,
            response=json.dumps(response) if response else None,
            status=status,
            duration_ms=duration_ms,
            error_message=error_message,
        )
        self.db.add(entry)
        await self.db.flush()
        return entry

    async def get_errors(
        self, since: datetime | None = None, limit: int = 100
    ) -> Sequence[MCPCallLog]:
        stmt = select(MCPCallLog).where(MCPCallLog.status != "success")
        if since:
            stmt = stmt.where(MCPCallLog.created_at >= since)
        result = await self.db.execute(
            stmt.order_by(MCPCallLog.created_at.desc()).limit(limit)
        )
        return result.scalars().all()


# ---------------------------------------------------------------------------
# Ontology Cache Repository
# ---------------------------------------------------------------------------


class OntologyCacheRepository(BaseRepository):
    """Lookup and store ICD/SNOMED/LOINC mappings."""

    async def lookup(
        self,
        source_system: str,
        source_code: str,
    ) -> Sequence[OntologyCache]:
        result = await self.db.execute(
            select(OntologyCache).where(
                OntologyCache.source_system == source_system,
                OntologyCache.source_code == source_code,
            )
        )
        return result.scalars().all()

    async def upsert(
        self,
        source_system: str,
        source_code: str,
        *,
        target_system: str | None = None,
        target_code: str | None = None,
        description: str | None = None,
        mapping_type: str | None = None,
        confidence: float = 1.0,
        source: str = "mimic",
    ) -> OntologyCache:
        # Check if exists
        existing = await self.db.execute(
            select(OntologyCache).where(
                OntologyCache.source_system == source_system,
                OntologyCache.source_code == source_code,
                OntologyCache.target_system == target_system,
                OntologyCache.target_code == target_code,
            )
        )
        entry = existing.scalar_one_or_none()
        if entry:
            return entry

        entry = OntologyCache(
            source_system=source_system,
            source_code=source_code,
            target_system=target_system,
            target_code=target_code,
            description=description,
            mapping_type=mapping_type,
            confidence=confidence,
            source=source,
        )
        self.db.add(entry)
        await self.db.flush()
        return entry


# ---------------------------------------------------------------------------
# Patient Repository
# ---------------------------------------------------------------------------


class PatientRepository(BaseRepository):
    """CRUD for patient records."""

    async def get_or_create(self, external_id: str) -> Patient:
        result = await self.db.execute(
            select(Patient).where(Patient.external_id == external_id)
        )
        patient = result.scalar_one_or_none()
        if patient:
            return patient

        patient = Patient(external_id=external_id)
        self.db.add(patient)
        await self.db.flush()
        return patient

    async def get_by_external_id(self, external_id: str) -> Patient | None:
        result = await self.db.execute(
            select(Patient).where(Patient.external_id == external_id)
        )
        return result.scalar_one_or_none()

    async def get_by_abha_id(self, abha_id: str) -> Patient | None:
        result = await self.db.execute(
            select(Patient).where(Patient.abha_id == abha_id)
        )
        return result.scalar_one_or_none()

    async def search(self, query: str, *, limit: int = 50) -> Sequence[Patient]:
        """Search patients by display_name, external_id, or abha_id."""
        pattern = f"%{query}%"
        result = await self.db.execute(
            select(Patient)
            .where(
                Patient.is_deleted == False,  # noqa: E712
                (
                    Patient.display_name.ilike(pattern)
                    | Patient.external_id.ilike(pattern)
                    | Patient.abha_id.ilike(pattern)
                ),
            )
            .limit(limit)
        )
        return result.scalars().all()

    async def soft_delete(self, patient_id: str) -> None:
        await self.db.execute(
            update(Patient)
            .where(Patient.id == patient_id)
            .values(is_deleted=True)
        )


# ---------------------------------------------------------------------------
# User Repository
# ---------------------------------------------------------------------------


class UserRepository(BaseRepository):
    """CRUD for user accounts."""

    async def get(self, user_id: str) -> User | None:
        result = await self.db.execute(
            select(User).where(User.id == user_id)
        )
        return result.scalar_one_or_none()

    async def get_by_email(self, email: str) -> User | None:
        result = await self.db.execute(
            select(User).where(User.email == email)
        )
        return result.scalar_one_or_none()

    async def create(
        self,
        email: str,
        display_name: str,
        *,
        password_hash: str | None = None,
        role: str = "clinician",
    ) -> User:
        user = User(
            email=email,
            display_name=display_name,
            password_hash=password_hash,
            role=role,
        )
        self.db.add(user)
        await self.db.flush()
        return user

    async def record_login(self, user_id: str) -> None:
        await self.db.execute(
            update(User)
            .where(User.id == user_id)
            .values(
                last_login_at=datetime.now(timezone.utc),
                failed_login_count=0,
            )
        )

    async def record_failed_login(self, user_id: str) -> int:
        """Increment failed login counter and return new count."""
        user = await self.get(user_id)
        if not user:
            return 0
        new_count = user.failed_login_count + 1
        await self.db.execute(
            update(User)
            .where(User.id == user_id)
            .values(failed_login_count=new_count)
        )
        return new_count

    async def lock_user(self, user_id: str, until: datetime) -> None:
        await self.db.execute(
            update(User)
            .where(User.id == user_id)
            .values(locked_until=until)
        )

    async def deactivate(self, user_id: str) -> None:
        await self.db.execute(
            update(User)
            .where(User.id == user_id)
            .values(is_active=False)
        )


# ---------------------------------------------------------------------------
# User API Key Repository
# ---------------------------------------------------------------------------


class UserAPIKeyRepository(BaseRepository):
    """CRUD for API keys."""

    async def create(
        self,
        user_id: str,
        key_hash: str,
        key_prefix: str,
        *,
        label: str | None = None,
        scopes: str | None = None,
        expires_at: datetime | None = None,
    ) -> UserAPIKey:
        api_key = UserAPIKey(
            user_id=user_id,
            key_hash=key_hash,
            key_prefix=key_prefix,
            label=label,
            scopes=scopes or "[]",
            expires_at=expires_at,
        )
        self.db.add(api_key)
        await self.db.flush()
        return api_key

    async def get_by_hash(self, key_hash: str) -> UserAPIKey | None:
        result = await self.db.execute(
            select(UserAPIKey).where(
                UserAPIKey.key_hash == key_hash,
                UserAPIKey.is_active == True,  # noqa: E712
            )
        )
        return result.scalar_one_or_none()

    async def revoke(self, key_id: str) -> None:
        await self.db.execute(
            update(UserAPIKey)
            .where(UserAPIKey.id == key_id)
            .values(is_active=False)
        )

    async def list_for_user(self, user_id: str) -> Sequence[UserAPIKey]:
        result = await self.db.execute(
            select(UserAPIKey)
            .where(UserAPIKey.user_id == user_id)
            .order_by(UserAPIKey.created_at.desc())
        )
        return result.scalars().all()

    async def touch(self, key_id: str) -> None:
        """Update last_used_at timestamp."""
        await self.db.execute(
            update(UserAPIKey)
            .where(UserAPIKey.id == key_id)
            .values(last_used_at=datetime.now(timezone.utc))
        )


# ---------------------------------------------------------------------------
# User Auth Token Repository
# ---------------------------------------------------------------------------


class UserAuthTokenRepository(BaseRepository):
    """CRUD for refresh tokens."""

    async def create(
        self,
        user_id: str,
        token_hash: str,
        expires_at: datetime,
        *,
        device_fingerprint: str | None = None,
        ip_address: str | None = None,
    ) -> UserAuthToken:
        token = UserAuthToken(
            user_id=user_id,
            token_hash=token_hash,
            expires_at=expires_at,
            device_fingerprint=device_fingerprint,
            ip_address=ip_address,
        )
        self.db.add(token)
        await self.db.flush()
        return token

    async def get_by_hash(self, token_hash: str) -> UserAuthToken | None:
        result = await self.db.execute(
            select(UserAuthToken).where(
                UserAuthToken.token_hash == token_hash,
                UserAuthToken.is_revoked == False,  # noqa: E712
            )
        )
        return result.scalar_one_or_none()

    async def revoke(self, token_id: str) -> None:
        await self.db.execute(
            update(UserAuthToken)
            .where(UserAuthToken.id == token_id)
            .values(is_revoked=True)
        )

    async def revoke_all_for_user(self, user_id: str) -> int:
        """Revoke all refresh tokens for a user (logout everywhere)."""
        result = await self.db.execute(
            update(UserAuthToken)
            .where(
                UserAuthToken.user_id == user_id,
                UserAuthToken.is_revoked == False,  # noqa: E712
            )
            .values(is_revoked=True)
        )
        return result.rowcount  # type: ignore[return-value]

    async def cleanup_expired(self) -> int:
        """Delete expired tokens."""
        result = await self.db.execute(
            delete(UserAuthToken)
            .where(UserAuthToken.expires_at < datetime.now(timezone.utc))
        )
        return result.rowcount  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Patient Consent Repository
# ---------------------------------------------------------------------------


class PatientConsentRepository(BaseRepository):
    """Append-only consent ledger."""

    async def grant(
        self,
        patient_id: str,
        consent_type: str,
        *,
        purpose: str | None = None,
        granted_to: str | None = None,
        ip_address: str | None = None,
        expires_at: datetime | None = None,
    ) -> PatientConsent:
        record = PatientConsent(
            patient_id=patient_id,
            consent_type=consent_type,
            action="grant",
            purpose=purpose,
            granted_to=granted_to,
            ip_address=ip_address,
            expires_at=expires_at,
        )
        self.db.add(record)
        await self.db.flush()
        return record

    async def revoke(
        self,
        patient_id: str,
        consent_type: str,
        *,
        ip_address: str | None = None,
    ) -> PatientConsent:
        record = PatientConsent(
            patient_id=patient_id,
            consent_type=consent_type,
            action="revoke",
            ip_address=ip_address,
        )
        self.db.add(record)
        await self.db.flush()
        return record

    async def is_granted(self, patient_id: str, consent_type: str) -> bool:
        """Check if the latest consent action for this type is 'grant'."""
        result = await self.db.execute(
            select(PatientConsent.action)
            .where(
                PatientConsent.patient_id == patient_id,
                PatientConsent.consent_type == consent_type,
            )
            .order_by(PatientConsent.created_at.desc())
            .limit(1)
        )
        action = result.scalar_one_or_none()
        return action == "grant"

    async def get_history(
        self,
        patient_id: str,
        *,
        consent_type: str | None = None,
        limit: int = 100,
    ) -> Sequence[PatientConsent]:
        stmt = select(PatientConsent).where(
            PatientConsent.patient_id == patient_id
        )
        if consent_type:
            stmt = stmt.where(PatientConsent.consent_type == consent_type)
        result = await self.db.execute(
            stmt.order_by(PatientConsent.created_at.desc()).limit(limit)
        )
        return result.scalars().all()


# ---------------------------------------------------------------------------
# Patient Health Record Repository
# ---------------------------------------------------------------------------


class PatientHealthRecordRepository(BaseRepository):
    """CRUD for ABHA patient health records."""

    async def create(
        self,
        patient_id: str,
        record_type: str,
        summary: str,
        *,
        source_system: str = "manual",
        source_record_id: str | None = None,
        coded_diagnosis: str | None = None,
        data: str | None = None,
        effective_date: datetime | None = None,
        provider_name: str | None = None,
    ) -> PatientHealthRecord:
        record = PatientHealthRecord(
            patient_id=patient_id,
            record_type=record_type,
            summary=summary,
            source_system=source_system,
            source_record_id=source_record_id,
            coded_diagnosis=coded_diagnosis,
            data=data or "{}",
            effective_date=effective_date,
            provider_name=provider_name,
        )
        self.db.add(record)
        await self.db.flush()
        return record

    async def get_for_patient(
        self,
        patient_id: str,
        *,
        record_type: str | None = None,
        limit: int = 50,
    ) -> Sequence[PatientHealthRecord]:
        stmt = select(PatientHealthRecord).where(
            PatientHealthRecord.patient_id == patient_id
        )
        if record_type:
            stmt = stmt.where(PatientHealthRecord.record_type == record_type)
        result = await self.db.execute(
            stmt.order_by(PatientHealthRecord.effective_date.desc().nullslast()).limit(limit)
        )
        return result.scalars().all()

    async def get_by_source(
        self,
        source_system: str,
        source_record_id: str,
    ) -> PatientHealthRecord | None:
        result = await self.db.execute(
            select(PatientHealthRecord).where(
                PatientHealthRecord.source_system == source_system,
                PatientHealthRecord.source_record_id == source_record_id,
            )
        )
        return result.scalar_one_or_none()


# ---------------------------------------------------------------------------
# Conversation Attachment Repository
# ---------------------------------------------------------------------------


class ConversationAttachmentRepository(BaseRepository):
    """CRUD for uploaded file metadata."""

    async def create(
        self,
        conversation_id: str,
        file_type: str,
        mime_type: str,
        file_name: str,
        file_size_bytes: int,
        storage_path: str,
        checksum_sha256: str,
    ) -> ConversationAttachment:
        attachment = ConversationAttachment(
            conversation_id=conversation_id,
            file_type=file_type,
            mime_type=mime_type,
            file_name=file_name,
            file_size_bytes=file_size_bytes,
            storage_path=storage_path,
            checksum_sha256=checksum_sha256,
        )
        self.db.add(attachment)
        await self.db.flush()
        return attachment

    async def update_processing(
        self,
        attachment_id: str,
        status: str,
        result: str | None = None,
    ) -> None:
        await self.db.execute(
            update(ConversationAttachment)
            .where(ConversationAttachment.id == attachment_id)
            .values(processing_status=status, processing_result=result)
        )

    async def get_for_conversation(
        self,
        conversation_id: str,
    ) -> Sequence[ConversationAttachment]:
        result = await self.db.execute(
            select(ConversationAttachment)
            .where(ConversationAttachment.conversation_id == conversation_id)
            .order_by(ConversationAttachment.created_at)
        )
        return result.scalars().all()


# ---------------------------------------------------------------------------
# Wearable Reading Repository
# ---------------------------------------------------------------------------


class WearableReadingRepository(BaseRepository):
    """CRUD for wearable sensor analysis results."""

    async def create(
        self,
        patient_id: str,
        reading_type: str,
        recorded_at: datetime,
        *,
        device_id: str | None = None,
        duration_seconds: float | None = None,
        mean_hr_bpm: float | None = None,
        sdnn_ms: float | None = None,
        rmssd_ms: float | None = None,
        pnn50_pct: float | None = None,
        lf_hf_ratio: float | None = None,
        mean_scl_us: float | None = None,
        scl_std: float | None = None,
        scr_count: int | None = None,
        stress_index: float | None = None,
        interpretation: str | None = None,
        risk_flags: str | None = None,
        data: str | None = None,
    ) -> WearableReading:
        reading = WearableReading(
            patient_id=patient_id,
            reading_type=reading_type,
            recorded_at=recorded_at,
            device_id=device_id,
            duration_seconds=duration_seconds,
            mean_hr_bpm=mean_hr_bpm,
            sdnn_ms=sdnn_ms,
            rmssd_ms=rmssd_ms,
            pnn50_pct=pnn50_pct,
            lf_hf_ratio=lf_hf_ratio,
            mean_scl_us=mean_scl_us,
            scl_std=scl_std,
            scr_count=scr_count,
            stress_index=stress_index,
            interpretation=interpretation,
            risk_flags=risk_flags,
            data=data,
        )
        self.db.add(reading)
        await self.db.flush()
        return reading

    async def get_for_patient(
        self,
        patient_id: str,
        *,
        reading_type: str | None = None,
        since: datetime | None = None,
        limit: int = 100,
    ) -> Sequence[WearableReading]:
        stmt = select(WearableReading).where(
            WearableReading.patient_id == patient_id
        )
        if reading_type:
            stmt = stmt.where(WearableReading.reading_type == reading_type)
        if since:
            stmt = stmt.where(WearableReading.recorded_at >= since)
        result = await self.db.execute(
            stmt.order_by(WearableReading.recorded_at.desc()).limit(limit)
        )
        return result.scalars().all()

    async def get_abnormal(
        self, *, limit: int = 50
    ) -> Sequence[WearableReading]:
        """Return readings with abnormal HR or high stress."""
        result = await self.db.execute(
            select(WearableReading)
            .where(
                (WearableReading.mean_hr_bpm < 50)
                | (WearableReading.mean_hr_bpm > 120)
                | (WearableReading.stress_index > 0.7)
            )
            .order_by(WearableReading.created_at.desc())
            .limit(limit)
        )
        return result.scalars().all()


# ---------------------------------------------------------------------------
# Explainability Report Repository
# ---------------------------------------------------------------------------


class ExplainabilityReportRepository(BaseRepository):
    """CRUD for explainability audit records."""

    async def create(
        self,
        conversation_id: str,
        trace_id: str,
        overall_confidence: float,
        *,
        confidence_breakdown: str | None = None,
        reasoning_chain: str | None = None,
        hypotheses: str | None = None,
        evidence_summary: str | None = None,
        patient_friendly_summary: str | None = None,
        limitations: str | None = None,
        disclaimer: str | None = None,
    ) -> ExplainabilityReport:
        report = ExplainabilityReport(
            conversation_id=conversation_id,
            trace_id=trace_id,
            overall_confidence=overall_confidence,
            confidence_breakdown=confidence_breakdown,
            reasoning_chain=reasoning_chain,
            hypotheses=hypotheses,
            evidence_summary=evidence_summary,
            patient_friendly_summary=patient_friendly_summary,
            limitations=limitations,
            disclaimer=disclaimer,
        )
        self.db.add(report)
        await self.db.flush()
        return report

    async def get_by_trace(self, trace_id: str) -> ExplainabilityReport | None:
        result = await self.db.execute(
            select(ExplainabilityReport)
            .where(ExplainabilityReport.trace_id == trace_id)
        )
        return result.scalar_one_or_none()

    async def get_low_confidence(
        self,
        threshold: float = 0.6,
        *,
        limit: int = 50,
    ) -> Sequence[ExplainabilityReport]:
        result = await self.db.execute(
            select(ExplainabilityReport)
            .where(ExplainabilityReport.overall_confidence < threshold)
            .order_by(ExplainabilityReport.created_at.desc())
            .limit(limit)
        )
        return result.scalars().all()


# ---------------------------------------------------------------------------
# Clinical Recommendation Repository
# ---------------------------------------------------------------------------


class ClinicalRecommendationRepository(BaseRepository):
    """CRUD for AI-generated clinical recommendations."""

    async def create_batch(
        self,
        conversation_id: str,
        trace_id: str,
        recommendations: list[dict[str, Any]],
    ) -> list[ClinicalRecommendation]:
        """Batch-insert recommendations from a RecommendationSet."""
        records = []
        for rec in recommendations:
            r = ClinicalRecommendation(
                conversation_id=conversation_id,
                trace_id=trace_id,
                category=rec.get("category", "general"),
                title=rec.get("title", ""),
                description=rec.get("description", ""),
                priority=rec.get("priority", "routine"),
                confidence=rec.get("confidence", 0.5),
                evidence_basis=json.dumps(rec.get("evidence_basis", [])),
                target_audience=rec.get("target_audience"),
                contraindications=json.dumps(rec.get("contraindications", [])),
            )
            self.db.add(r)
            records.append(r)
        await self.db.flush()
        return records

    async def get_for_conversation(
        self, conversation_id: str
    ) -> Sequence[ClinicalRecommendation]:
        result = await self.db.execute(
            select(ClinicalRecommendation)
            .where(ClinicalRecommendation.conversation_id == conversation_id)
            .order_by(ClinicalRecommendation.created_at)
        )
        return result.scalars().all()

    async def get_critical(
        self, *, limit: int = 50
    ) -> Sequence[ClinicalRecommendation]:
        result = await self.db.execute(
            select(ClinicalRecommendation)
            .where(ClinicalRecommendation.priority.in_(["critical", "high"]))
            .order_by(ClinicalRecommendation.created_at.desc())
            .limit(limit)
        )
        return result.scalars().all()

    async def mark_acted_upon(self, rec_id: str, acted: bool) -> None:
        await self.db.execute(
            update(ClinicalRecommendation)
            .where(ClinicalRecommendation.id == rec_id)
            .values(was_acted_upon=acted)
        )


# ---------------------------------------------------------------------------
# Context Analysis Repository
# ---------------------------------------------------------------------------


class ContextAnalysisRepository(BaseRepository):
    """CRUD for context analysis results."""

    async def create(
        self,
        conversation_id: str,
        trace_id: str,
        clinical_urgency: str,
        *,
        symptoms_extracted: str | None = None,
        symptom_count: int = 0,
        behavioral_patterns: str | None = None,
        risk_factors: str | None = None,
        temporal_context: str | None = None,
        longitudinal_summary: str | None = None,
        wearable_data_used: bool = False,
    ) -> ContextAnalysis:
        analysis = ContextAnalysis(
            conversation_id=conversation_id,
            trace_id=trace_id,
            clinical_urgency=clinical_urgency,
            symptoms_extracted=symptoms_extracted,
            symptom_count=symptom_count,
            behavioral_patterns=behavioral_patterns,
            risk_factors=risk_factors,
            temporal_context=temporal_context,
            longitudinal_summary=longitudinal_summary,
            wearable_data_used=wearable_data_used,
        )
        self.db.add(analysis)
        await self.db.flush()
        return analysis

    async def get_by_trace(self, trace_id: str) -> ContextAnalysis | None:
        result = await self.db.execute(
            select(ContextAnalysis)
            .where(ContextAnalysis.trace_id == trace_id)
        )
        return result.scalar_one_or_none()

    async def get_urgent(
        self, *, limit: int = 50
    ) -> Sequence[ContextAnalysis]:
        result = await self.db.execute(
            select(ContextAnalysis)
            .where(ContextAnalysis.clinical_urgency.in_(["emergency", "urgent"]))
            .order_by(ContextAnalysis.created_at.desc())
            .limit(limit)
        )
        return result.scalars().all()


# ---------------------------------------------------------------------------
# Knowledge Gap Repository
# ---------------------------------------------------------------------------


class KnowledgeGapRepository(BaseRepository):
    """CRUD for knowledge gap tracking."""

    async def upsert(
        self,
        domain: str,
        topic: str,
        confidence: float,
        *,
        severity: str = "moderate",
        query_text: str | None = None,
        conversation_id: str | None = None,
        trace_id: str | None = None,
    ) -> KnowledgeGap:
        """Create or increment a knowledge gap, and log the occurrence."""
        result = await self.db.execute(
            select(KnowledgeGap).where(
                KnowledgeGap.domain == domain,
                KnowledgeGap.topic == topic,
            )
        )
        gap = result.scalar_one_or_none()

        now = datetime.now(timezone.utc)
        if gap:
            # Update running average
            new_count = gap.occurrence_count + 1
            new_avg = (gap.avg_confidence * gap.occurrence_count + confidence) / new_count
            await self.db.execute(
                update(KnowledgeGap)
                .where(KnowledgeGap.id == gap.id)
                .values(
                    occurrence_count=new_count,
                    avg_confidence=new_avg,
                    last_seen=now,
                    severity=severity,
                )
            )
        else:
            gap = KnowledgeGap(
                domain=domain,
                topic=topic,
                severity=severity,
                occurrence_count=1,
                avg_confidence=confidence,
                first_seen=now,
                last_seen=now,
            )
            self.db.add(gap)
            await self.db.flush()

        # Log the occurrence
        if trace_id:
            occ = KnowledgeGapOccurrence(
                gap_id=gap.id,
                conversation_id=conversation_id,
                trace_id=trace_id,
                confidence=confidence,
                query_text=query_text,
            )
            self.db.add(occ)
            await self.db.flush()

        return gap

    async def get_unresolved(
        self,
        *,
        severity: str | None = None,
        domain: str | None = None,
        limit: int = 50,
    ) -> Sequence[KnowledgeGap]:
        stmt = select(KnowledgeGap).where(KnowledgeGap.is_resolved == False)  # noqa: E712
        if severity:
            stmt = stmt.where(KnowledgeGap.severity == severity)
        if domain:
            stmt = stmt.where(KnowledgeGap.domain == domain)
        result = await self.db.execute(
            stmt.order_by(KnowledgeGap.occurrence_count.desc()).limit(limit)
        )
        return result.scalars().all()

    async def resolve(self, gap_id: str) -> None:
        await self.db.execute(
            update(KnowledgeGap)
            .where(KnowledgeGap.id == gap_id)
            .values(is_resolved=True, resolved_at=datetime.now(timezone.utc))
        )

    async def get_domain_stats(self) -> list[dict[str, Any]]:
        """Return aggregated stats per domain."""
        result = await self.db.execute(
            select(
                KnowledgeGap.domain,
                func.count().label("gap_count"),
                func.sum(KnowledgeGap.occurrence_count).label("total_occurrences"),
                func.avg(KnowledgeGap.avg_confidence).label("avg_confidence"),
            )
            .where(KnowledgeGap.is_resolved == False)  # noqa: E712
            .group_by(KnowledgeGap.domain)
            .order_by(func.count().desc())
        )
        return [
            {
                "domain": row.domain,
                "gap_count": row.gap_count,
                "total_occurrences": row.total_occurrences,
                "avg_confidence": float(row.avg_confidence or 0),
            }
            for row in result
        ]


# ---------------------------------------------------------------------------
# Audit Log Repository
# ---------------------------------------------------------------------------


class AuditLogRepository(BaseRepository):
    """Append-only audit trail for security-sensitive operations."""

    async def log(
        self,
        action: str,
        resource_type: str,
        *,
        user_id: str | None = None,
        resource_id: str | None = None,
        details: str | None = None,
        ip_address: str | None = None,
        user_agent: str | None = None,
        outcome: str = "success",
    ) -> AuditLog:
        entry = AuditLog(
            user_id=user_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            details=details,
            ip_address=ip_address,
            user_agent=user_agent,
            outcome=outcome,
        )
        self.db.add(entry)
        await self.db.flush()
        return entry

    async def get_for_user(
        self,
        user_id: str,
        *,
        limit: int = 100,
    ) -> Sequence[AuditLog]:
        result = await self.db.execute(
            select(AuditLog)
            .where(AuditLog.user_id == user_id)
            .order_by(AuditLog.created_at.desc())
            .limit(limit)
        )
        return result.scalars().all()

    async def get_denied(
        self,
        *,
        since: datetime | None = None,
        limit: int = 100,
    ) -> Sequence[AuditLog]:
        stmt = select(AuditLog).where(AuditLog.outcome == "denied")
        if since:
            stmt = stmt.where(AuditLog.created_at >= since)
        result = await self.db.execute(
            stmt.order_by(AuditLog.created_at.desc()).limit(limit)
        )
        return result.scalars().all()

    async def get_for_resource(
        self,
        resource_type: str,
        resource_id: str,
        *,
        limit: int = 50,
    ) -> Sequence[AuditLog]:
        result = await self.db.execute(
            select(AuditLog)
            .where(
                AuditLog.resource_type == resource_type,
                AuditLog.resource_id == resource_id,
            )
            .order_by(AuditLog.created_at.desc())
            .limit(limit)
        )
        return result.scalars().all()


# ---------------------------------------------------------------------------
# EHR Connection Repository
# ---------------------------------------------------------------------------


class EHRConnectionRepository(BaseRepository):
    """CRUD for external EHR/FHIR server configurations."""

    async def create(
        self,
        name: str,
        base_url: str,
        *,
        auth_type: str = "bearer",
        encrypted_credentials: str | None = None,
        fhir_version: str = "R4",
    ) -> EHRConnection:
        conn = EHRConnection(
            name=name,
            base_url=base_url,
            auth_type=auth_type,
            encrypted_credentials=encrypted_credentials,
            fhir_version=fhir_version,
        )
        self.db.add(conn)
        await self.db.flush()
        return conn

    async def get_active(self) -> Sequence[EHRConnection]:
        result = await self.db.execute(
            select(EHRConnection).where(EHRConnection.is_active == True)  # noqa: E712
        )
        return result.scalars().all()

    async def update_sync_status(
        self,
        connection_id: str,
        status: str,
    ) -> None:
        await self.db.execute(
            update(EHRConnection)
            .where(EHRConnection.id == connection_id)
            .values(
                last_sync_at=datetime.now(timezone.utc),
                last_sync_status=status,
            )
        )

    async def deactivate(self, connection_id: str) -> None:
        await self.db.execute(
            update(EHRConnection)
            .where(EHRConnection.id == connection_id)
            .values(is_active=False)
        )
