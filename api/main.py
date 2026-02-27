"""
FastAPI application entry point.

Start with::

    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from api.routes import chat, health, auth, patients, upload, analytics

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Request Timeout Middleware — prevents individual requests from hanging
# ---------------------------------------------------------------------------


class RequestTimeoutMiddleware(BaseHTTPMiddleware):
    """Cancel requests that exceed PIPELINE_TIMEOUT_SECONDS."""

    async def dispatch(self, request: Request, call_next) -> Response:
        import asyncio as _aio
        from core.config import PIPELINE_TIMEOUT_SECONDS

        # Only apply timeout to mutation endpoints (chat, query)
        if request.url.path in ("/chat", "/chat/stream", "/ws"):
            try:
                response = await _aio.wait_for(
                    call_next(request),
                    timeout=PIPELINE_TIMEOUT_SECONDS,
                )
                return response
            except _aio.TimeoutError:
                logger.warning(
                    "request_timeout",
                    path=request.url.path,
                    timeout=PIPELINE_TIMEOUT_SECONDS,
                )
                return JSONResponse(
                    status_code=504,
                    content={"detail": "Request timed out. Please try again."},
                )
        return await call_next(request)


# ---------------------------------------------------------------------------
# Lifespan — startup / shutdown hooks
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load agents, embedding model, and start MCP server on startup."""
    import asyncio
    import subprocess
    import sys
    logger.info("api_startup")

    mcp_process = None

    # --- Start MCP server as a subprocess ---
    try:
        from core.config import MCP_SERVER_HOST, MCP_SERVER_PORT
        mcp_process = subprocess.Popen(
            [sys.executable, "-m", "mcp.server", "--host", MCP_SERVER_HOST, "--port", str(MCP_SERVER_PORT)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        # Wait briefly for MCP server to start
        await asyncio.sleep(2)
        if mcp_process.poll() is None:
            logger.info("mcp_server_started", pid=mcp_process.pid, port=MCP_SERVER_PORT)
        else:
            logger.warning("mcp_server_failed_to_start", returncode=mcp_process.returncode)
            mcp_process = None
    except Exception as exc:
        logger.warning("mcp_server_start_error", error=str(exc))

    # --- Initialize database ---
    try:
        from db.engine import init_db
        await init_db()
        logger.info("database_initialized")
    except Exception as exc:
        logger.warning("database_init_error", error=str(exc))

    # --- Pre-load agents ---
    try:
        from agents.orchestrator import Orchestrator
        orch = Orchestrator()
        orch._ensure_agents()
        logger.info("agents_preloaded")
    except Exception as exc:
        logger.warning("agents_preload_error", error=str(exc))

    # --- Pre-load embedding model ---
    try:
        from data.indexer import MimicIndexer
        await asyncio.to_thread(MimicIndexer._ensure_embed_model)
        logger.info("embed_model_preloaded")
    except Exception as exc:
        logger.warning("embed_model_preload_error", error=str(exc))

    # --- Pre-load LLM (verify API connectivity) ---
    try:
        from core.model import load_llm
        llm = await asyncio.to_thread(load_llm)
        logger.info("llm_preloaded", type=type(llm).__name__)
    except Exception as exc:
        logger.warning("llm_preload_error", error=str(exc))

    # --- Bootstrap provider registry (swappable backends) ---
    try:
        from core.bootstrap import bootstrap_providers
        registry = await bootstrap_providers()
        app.state.provider_registry = registry
        logger.info("provider_registry_bootstrapped", providers=registry.list_providers())
    except Exception as exc:
        logger.warning("provider_bootstrap_error", error=str(exc))

    yield

    # --- Shutdown: close database pool ---
    try:
        from db.engine import close_db
        await close_db()
        logger.info("database_pool_closed")
    except Exception as exc:
        logger.warning("database_close_error", error=str(exc))

    # --- Shutdown: stop MCP server ---
    if mcp_process and mcp_process.poll() is None:
        logger.info("mcp_server_stopping", pid=mcp_process.pid)
        mcp_process.terminate()
        try:
            mcp_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            mcp_process.kill()
        logger.info("mcp_server_stopped")

    logger.info("api_shutdown")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Medical AI Chat Assistant",
    description=(
        "Clinical reasoning API backed by MIMIC-IV data, "
        "a 12-layer multi-agent system, and LangGraph pipelines."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Rate Limiting (Redis-backed in production for multi-worker support)
# ---------------------------------------------------------------------------

_rate_limit_storage = os.environ.get("RATE_LIMIT_STORAGE", "memory").lower()
if _rate_limit_storage == "redis":
    try:
        from core.config import REDIS_URL
        limiter = Limiter(
            key_func=get_remote_address,
            default_limits=["60/minute"],
            storage_uri=REDIS_URL,
        )
        logger.info("rate_limiter_init", backend="redis", uri=REDIS_URL)
    except Exception as exc:
        logger.warning("rate_limiter_redis_fallback", error=str(exc))
        limiter = Limiter(key_func=get_remote_address, default_limits=["60/minute"])
else:
    limiter = Limiter(key_func=get_remote_address, default_limits=["60/minute"])
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


# ---------------------------------------------------------------------------
# CORS — restricted to explicit origins (default: localhost dev)
# ---------------------------------------------------------------------------

_ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "ALLOWED_ORIGINS",
        "http://localhost:8000,http://localhost:3000,http://127.0.0.1:8000"
    ).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)


# ---------------------------------------------------------------------------
# Security Headers Middleware
# ---------------------------------------------------------------------------


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add security headers to all responses."""

    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), geolocation=()"
        # HSTS only when behind TLS
        if os.environ.get("ENABLE_HSTS", "").lower() == "true":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; "
            "media-src 'self' blob:; "
            "connect-src 'self' ws: wss:; "
            "frame-ancestors 'none'"
        )
        return response


app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RequestTimeoutMiddleware)


# ---------------------------------------------------------------------------
# Request logging middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log every HTTP request with timing."""
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()

    logger.info(
        "http_request_start",
        method=request.method,
        path=request.url.path,
        request_id=request_id,
    )

    try:
        response = await call_next(request)
    except Exception as exc:
        elapsed = time.perf_counter() - start
        logger.error(
            "http_request_error",
            method=request.method,
            path=request.url.path,
            error=str(exc),
            elapsed_s=round(elapsed, 3),
            request_id=request_id,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    elapsed = time.perf_counter() - start
    logger.info(
        "http_request_done",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        elapsed_s=round(elapsed, 3),
        request_id=request_id,
    )
    return response


# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("unhandled_exception", path=request.url.path, error=str(exc))
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please try again later."},
    )


# ---------------------------------------------------------------------------
# Resilience monitoring endpoint
# ---------------------------------------------------------------------------


@app.get("/health/resilience", tags=["monitoring"])
async def resilience_status():
    """Return circuit breaker, concurrency limiter, and memory metrics.

    This endpoint should be polled by monitoring systems (Prometheus,
    Datadog, Grafana) to detect early signs of cascade failure.
    """
    from core.model import _llm_circuit, _get_llm_semaphore
    from memory.working_memory import _REDIS_AVAILABLE

    sem = _get_llm_semaphore()
    return {
        "circuit_breakers": {
            "llm_inference": _llm_circuit.metrics,
        },
        "concurrency_limiters": {
            "llm_concurrent": sem.metrics,
        },
        "redis_available": _REDIS_AVAILABLE,
        "timestamp": time.time(),
    }


# ---------------------------------------------------------------------------
# Include route modules
# ---------------------------------------------------------------------------

app.include_router(health.router)
app.include_router(chat.router)
app.include_router(auth.router)
app.include_router(patients.router)
app.include_router(upload.router)
app.include_router(analytics.router)

# ---------------------------------------------------------------------------
# Serve the chat frontend
# ---------------------------------------------------------------------------

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Serve favicon — use file if present, otherwise inline SVG."""
    ico_path = _FRONTEND_DIR / "favicon.ico"
    if ico_path.exists():
        return FileResponse(ico_path, media_type="image/x-icon")
    # Inline SVG medical cross as fallback
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        '<rect width="32" height="32" rx="6" fill="#00bfa6"/>'
        '<rect x="13" y="6" width="6" height="20" rx="1" fill="#fff"/>'
        '<rect x="6" y="13" width="20" height="6" rx="1" fill="#fff"/>'
        '</svg>'
    )
    from fastapi.responses import Response
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/chat", include_in_schema=False)
async def serve_chat_ui():
    """Serve the main chat HTML page."""
    html_path = _FRONTEND_DIR / "index.html"
    if html_path.exists():
        return FileResponse(html_path, media_type="text/html")
    return JSONResponse({"error": "Frontend not found"}, status_code=404)


# Mount static assets (CSS, JS, images) under /static
if _FRONTEND_DIR.exists():
    app.mount(
        "/static",
        StaticFiles(directory=str(_FRONTEND_DIR)),
        name="static",
    )


# ---------------------------------------------------------------------------
# Root redirect
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return {
        "service": "Medical AI Chat Assistant",
        "docs": "/docs",
        "health": "/health",
    }
