"""
Analytics routes — knowledge gap reports, coverage metrics, and system insights.
All endpoints require authentication with view_analytics permission.
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends

from api.schemas import KnowledgeGapSummary, CoverageReportResponse
from api.dependencies import require_permission

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/analytics", tags=["analytics"])

# ---------------------------------------------------------------------------
# Singleton KnowledgeGapDetector
# ---------------------------------------------------------------------------

_gap_detector = None


def _get_gap_detector():
    global _gap_detector
    if _gap_detector is None:
        from agents.knowledge_gap_detector import KnowledgeGapDetector
        _gap_detector = KnowledgeGapDetector(persist_dir="data/knowledge_gaps")
    return _gap_detector


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.get("/knowledge-gaps", response_model=KnowledgeGapSummary)
async def get_knowledge_gaps(
    severity: str = "",
    domain: str = "",
    user: dict = Depends(require_permission("view_analytics")),
):
    """Return identified knowledge gaps, optionally filtered by severity or domain."""
    detector = _get_gap_detector()
    gaps = detector.get_gaps(
        severity=severity or None,
        domain=domain or None,
    )

    by_severity: dict[str, int] = {}
    by_domain: dict[str, int] = {}
    for g in gaps:
        by_severity[g.severity] = by_severity.get(g.severity, 0) + 1
        by_domain[g.domain] = by_domain.get(g.domain, 0) + 1

    return KnowledgeGapSummary(
        total_gaps=len(gaps),
        by_severity=by_severity,
        by_domain=by_domain,
        gaps=[g.__dict__ for g in gaps],
    )


@router.get("/coverage", response_model=CoverageReportResponse)
async def get_coverage(user: dict = Depends(require_permission("view_analytics"))):
    """Return the knowledge coverage report across medical domains."""
    detector = _get_gap_detector()
    report = detector.generate_coverage_report()

    return CoverageReportResponse(
        total_interactions=report.total_queries_analyzed,
        domains_covered=report.well_covered_domains,
        avg_confidence=report.avg_confidence,
        gap_count=report.gaps_identified,
        coverage_percentage=100.0 - report.low_confidence_pct,
    )


@router.get("/domain-stats")
async def get_domain_stats(user: dict = Depends(require_permission("view_analytics"))):
    """Return per-domain gap statistics."""
    detector = _get_gap_detector()
    stats = detector.get_domain_stats()
    return {"domains": stats}
