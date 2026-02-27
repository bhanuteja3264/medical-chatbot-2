"""
API request / response schemas (Pydantic models for the REST layer).
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class UserRole(str, Enum):
    """Allowed user roles (self-registration limited to clinician)."""
    clinician = "clinician"
    physician = "physician"
    admin = "admin"
    system = "system"


class RecordType(str, Enum):
    """Valid health record types."""
    diagnosis = "diagnosis"
    lab = "lab"
    medication = "medication"
    note = "note"
    imaging = "imaging"


class Gender(str, Enum):
    male = "male"
    female = "female"
    other = "other"
    unknown = "unknown"


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

# Regex: only alphanumeric, hyphens, underscores (prevents log injection)
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{0,128}$")


class ChatRequest(BaseModel):
    """POST /chat – request body."""

    query: str = Field(..., min_length=1, max_length=4096, description="Clinical question")
    session_id: str = Field(default="", max_length=128, description="Session identifier (auto-generated if empty)")
    patient_id: str = Field(default="", max_length=64, description="Optional patient context")

    @field_validator("session_id", "patient_id")
    @classmethod
    def validate_safe_id(cls, v: str) -> str:
        if v and not _SAFE_ID_RE.match(v):
            raise ValueError("ID must be alphanumeric with hyphens/underscores only (max 128 chars)")
        return v


class FeedbackRequest(BaseModel):
    """POST /feedback – physician RL feedback."""

    trace_id: str = Field(..., description="Trace identifier from original response")
    rating: float = Field(..., ge=0.0, le=1.0, description="Quality rating 0-1")
    comment: str = Field(default="", description="Optional textual feedback")


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------


class ChatResponse(BaseModel):
    """POST /chat – response body."""

    trace_id: str
    session_id: str
    response: str
    confidence: float = 0.0
    requires_physician_review: bool = False
    intent: str = "educational"
    node_trace: list[str] = Field(default_factory=list)
    output_valid: bool = True
    output_issues: list[str] = Field(default_factory=list)
    hypotheses: list[dict[str, Any]] = Field(default_factory=list)
    specialist_results: dict[str, Any] = Field(default_factory=dict)
    explainability_report: dict[str, Any] = Field(default_factory=dict)
    recommendations: dict[str, Any] = Field(default_factory=dict)
    knowledge_gaps: list[dict[str, Any]] = Field(default_factory=list)
    context_analysis: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """GET /health – service health."""

    status: str = "ok"
    version: str = "0.1.0"
    agents_loaded: int = 0
    graph_backend: str = "sequential"


class HITLQueueItem(BaseModel):
    """Single item in the HITL review queue."""

    trace_id: str
    session_id: str
    query: str
    response: str
    confidence: float


class HITLQueueResponse(BaseModel):
    """GET /hitl/queue – pending items."""

    count: int
    items: list[HITLQueueItem]


# ---------------------------------------------------------------------------
# Auth schemas
# ---------------------------------------------------------------------------


class AuthRegisterRequest(BaseModel):
    """POST /auth/register – new user."""

    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=8, max_length=128)
    role: str = Field(default="clinician", description="Role (self-registration always clinician)")
    email: str = Field(default="", max_length=254)

    @field_validator("role")
    @classmethod
    def validate_registration_role(cls, v: str) -> str:
        """Self-registration allows clinician or physician roles only.
        Admin/system roles require elevation by an existing admin."""
        allowed = {"clinician", "physician"}
        if v not in allowed:
            return "clinician"
        return v

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        if v and not re.match(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}$", v):
            raise ValueError("Invalid email format")
        return v.lower().strip() if v else ""

    @field_validator("password")
    @classmethod
    def validate_password_complexity(cls, v: str) -> str:
        """Enforce password complexity: uppercase, lowercase, digit, special char."""
        if not re.search(r"[A-Z]", v):
            raise ValueError("Password must contain at least one uppercase letter")
        if not re.search(r"[a-z]", v):
            raise ValueError("Password must contain at least one lowercase letter")
        if not re.search(r"\d", v):
            raise ValueError("Password must contain at least one digit")
        if not re.search(r"[!@#$%^&*(),.?\":{}|<>]", v):
            raise ValueError("Password must contain at least one special character")
        return v


class AuthLoginRequest(BaseModel):
    """POST /auth/login – credentials."""

    username: str = Field(..., max_length=64)
    password: str = Field(..., max_length=128)


class AuthTokenResponse(BaseModel):
    """Token pair returned on successful login/register."""

    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = 3600
    role: str = ""
    username: str = ""


class AuthRefreshRequest(BaseModel):
    """POST /auth/refresh – refresh token exchange."""

    refresh_token: str


# ---------------------------------------------------------------------------
# ABHA / Patient schemas
# ---------------------------------------------------------------------------


class ABHARegisterRequest(BaseModel):
    """POST /patients – register patient with ABHA."""

    name: str = Field(..., min_length=1, max_length=200)
    date_of_birth: str = Field(..., description="YYYY-MM-DD")
    gender: Gender = Field(default=Gender.unknown)
    phone: str = Field(default="", max_length=20)
    email: str = Field(default="", max_length=254)
    address: str = Field(default="", max_length=500)

    @field_validator("date_of_birth")
    @classmethod
    def validate_dob(cls, v: str) -> str:
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", v):
            raise ValueError("date_of_birth must be YYYY-MM-DD format")
        return v


class ABHAPatientResponse(BaseModel):
    """Patient info with ABHA ID."""

    abha_id: str
    name: str
    date_of_birth: str
    gender: str
    registered_at: str
    consent_granted: bool = False


class ConsentRequest(BaseModel):
    """POST /patients/{abha_id}/consent."""

    purpose: str = Field(default="treatment", max_length=200, description="Purpose of consent")
    granted_to: str = Field(default="system", max_length=100)
    grant: bool = Field(default=True, description="True to grant, False to revoke")


class HealthRecordRequest(BaseModel):
    """POST /patients/{abha_id}/records – add a health record."""

    record_type: RecordType = Field(..., description="diagnosis | lab | medication | note | imaging")
    description: str = Field(..., max_length=5000)
    data: dict[str, Any] = Field(default_factory=dict)
    source: str = Field(default="manual", max_length=100)

    @field_validator("data")
    @classmethod
    def validate_data_size(cls, v: dict) -> dict:
        """Prevent excessively large nested payloads."""
        import json
        serialized = json.dumps(v)
        if len(serialized) > 50_000:  # 50KB limit
            raise ValueError("Health record data payload too large (max 50KB)")
        return v


# ---------------------------------------------------------------------------
# File upload schemas
# ---------------------------------------------------------------------------


class FileUploadResponse(BaseModel):
    """Response from file upload endpoints."""

    filename: str
    content_type: str
    analysis: dict[str, Any] = Field(default_factory=dict)
    status: str = "processed"


# ---------------------------------------------------------------------------
# Analytics schemas
# ---------------------------------------------------------------------------


class KnowledgeGapSummary(BaseModel):
    """GET /analytics/knowledge-gaps summary."""

    total_gaps: int = 0
    by_severity: dict[str, int] = Field(default_factory=dict)
    by_domain: dict[str, int] = Field(default_factory=dict)
    gaps: list[dict[str, Any]] = Field(default_factory=list)


class CoverageReportResponse(BaseModel):
    """GET /analytics/coverage."""

    total_interactions: int = 0
    domains_covered: list[str] = Field(default_factory=list)
    avg_confidence: float = 0.0
    gap_count: int = 0
    coverage_percentage: float = 0.0
