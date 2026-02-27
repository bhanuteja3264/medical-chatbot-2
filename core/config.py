"""
Core application configuration.

Loads settings from .env and provides typed access to all config values.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root (override=True ensures .env values take precedence
# over any system-level environment variables)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env", override=True)


# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------
MEDGEMMA_MODEL_ID: str = os.getenv("MEDGEMMA_MODEL_ID", "google/medgemma-1.5-4b-it")
HF_TOKEN: str = os.getenv("HF_TOKEN", "")
TORCH_DEVICE: str = os.getenv("TORCH_DEVICE", "cpu")

# ---------------------------------------------------------------------------
# Service URLs
# ---------------------------------------------------------------------------
REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
MCP_SERVER_HOST: str = os.getenv("MCP_SERVER_HOST", "localhost")
MCP_SERVER_PORT: int = int(os.getenv("MCP_SERVER_PORT", "8765"))
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
CONFIDENCE_HITL_THRESHOLD: float = float(os.getenv("CONFIDENCE_HITL_THRESHOLD", "0.75"))
SPECIFICITY_MIN_SCORE: float = float(os.getenv("SPECIFICITY_MIN_SCORE", "0.70"))
MAX_REFLECTION_ITERATIONS: int = int(os.getenv("MAX_REFLECTION_ITERATIONS", "3"))
FALLBACK_MODEL_ID: str = os.getenv("FALLBACK_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")
LLM_BACKEND: str = os.getenv("LLM_BACKEND", "api")

# ---------------------------------------------------------------------------
# Cost optimization knobs
# ---------------------------------------------------------------------------
# Per-stage max token limits — avoids wasting tokens on short tasks
MAX_TOKENS_SYNTHESIS: int = int(os.getenv("MAX_TOKENS_SYNTHESIS", "1024"))      # Main response: full
MAX_TOKENS_REFLECTION: int = int(os.getenv("MAX_TOKENS_REFLECTION", "512"))     # Reflection: shorter
# LLM response cache TTL — longer = more savings, staler responses
LLM_CACHE_TTL_SECONDS: int = int(os.getenv("LLM_CACHE_TTL_SECONDS", "3600"))    # 1 hour (was 600s)
# PipelineTrace sampling rate (0.0–1.0) — reduce DB write amplification
TRACE_SAMPLE_RATE: float = float(os.getenv("TRACE_SAMPLE_RATE", "0.1"))         # Log 10% of traces
# Episodic memory TTL (days) — auto-prune old JSONL episodes
EPISODIC_TTL_DAYS: int = int(os.getenv("EPISODIC_TTL_DAYS", "90"))

# ---------------------------------------------------------------------------
# Resilience / traffic-spike safeguards
# ---------------------------------------------------------------------------
# LLM inference timeout (seconds) — prevents hanging on HF API
LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "45"))
# Circuit breaker: trips after N consecutive LLM failures
LLM_CB_FAILURE_THRESHOLD: int = int(os.getenv("LLM_CB_FAILURE_THRESHOLD", "5"))
# Circuit breaker: cooldown before half-open (seconds)
LLM_CB_RECOVERY_SECONDS: float = float(os.getenv("LLM_CB_RECOVERY_SECONDS", "30"))
# Max concurrent LLM inference calls per worker
LLM_MAX_CONCURRENT: int = int(os.getenv("LLM_MAX_CONCURRENT", "8"))
# Max queued LLM callers before rejecting (0 = unlimited)
LLM_MAX_WAITERS: int = int(os.getenv("LLM_MAX_WAITERS", "20"))
# Overall request timeout for the full pipeline (seconds)
PIPELINE_TIMEOUT_SECONDS: float = float(os.getenv("PIPELINE_TIMEOUT_SECONDS", "120"))
# Self-reflection total timeout (prevents 90s+ loops)
REFLECTION_TIMEOUT_SECONDS: float = float(os.getenv("REFLECTION_TIMEOUT_SECONDS", "30"))
# Redis re-check interval (seconds) — recover from transient outages
REDIS_RECHECK_INTERVAL: int = int(os.getenv("REDIS_RECHECK_INTERVAL", "60"))
# WorkingMemory dict fallback max keys (prevents OOM)
WM_FALLBACK_MAX_KEYS: int = int(os.getenv("WM_FALLBACK_MAX_KEYS", "5000"))

# ---------------------------------------------------------------------------
# Provider / backend selection (scalability)
# ---------------------------------------------------------------------------
AUTH_BACKEND: str = os.getenv("AUTH_BACKEND", "memory")          # "memory" | "db"
HITL_BACKEND: str = os.getenv("HITL_BACKEND", "memory")          # "memory" | "db"
CHROMA_MODE: str = os.getenv("CHROMA_MODE", "persistent")        # "persistent" | "client"
CHROMA_HOST: str = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT: int = int(os.getenv("CHROMA_PORT", "8000"))
RATE_LIMIT_STORAGE: str = os.getenv("RATE_LIMIT_STORAGE", "memory")  # "memory" | "redis"
API_WORKERS: int = int(os.getenv("API_WORKERS", "1"))
REQUIRE_AUTH: bool = os.getenv("REQUIRE_AUTH", "false").lower() == "true"
