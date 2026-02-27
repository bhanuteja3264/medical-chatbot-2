"""
Provider Bootstrap — environment-aware backend selection.

On application startup, call ``bootstrap_providers()`` to configure
the :class:`ProviderRegistry` with the correct backend for each
protocol based on environment variables.

Environment-driven decisions:

- ``AUTH_BACKEND=db`` → DatabaseAuthBackend (production)
- ``AUTH_BACKEND=memory`` → InMemoryAuthBackend (dev, default)
- ``HITL_BACKEND=db`` → DatabaseHITLQueue (production)
- ``HITL_BACKEND=memory`` → InMemoryHITLQueue (dev, default)
- ``CHROMA_MODE=client`` → ChromaDB HttpClient (production)
- ``CHROMA_MODE=persistent`` → ChromaDB PersistentClient (dev, default)
- ``RATE_LIMIT_STORAGE=redis`` → Redis-backed rate limiter (production)
- ``RATE_LIMIT_STORAGE=memory`` → In-memory rate limiter (dev, default)

Usage::

    # In api/main.py lifespan:
    from core.bootstrap import bootstrap_providers
    await bootstrap_providers()

    # Anywhere in the app:
    from core.providers import ProviderRegistry
    registry = ProviderRegistry()
    llm = registry.get("llm")
    auth = registry.get("auth")
"""

from __future__ import annotations

import os

import structlog

from core.providers import ProviderRegistry

logger = structlog.get_logger(__name__)


async def bootstrap_providers() -> ProviderRegistry:
    """Auto-configure all provider backends from environment variables.

    Returns the populated ProviderRegistry singleton.
    """
    registry = ProviderRegistry()

    # --- LLM Provider ---
    try:
        from core.model import load_llm
        llm = load_llm()
        registry.register("llm", llm)
        logger.info("provider_registered", name="llm", backend=type(llm).__name__)
    except Exception as exc:
        logger.warning("provider_llm_failed", error=str(exc))

    # --- Auth Backend ---
    auth_backend_type = os.environ.get("AUTH_BACKEND", "memory").lower()
    if auth_backend_type == "db":
        try:
            from db.engine import get_async_session
            from core.adapters import DatabaseAuthBackend
            auth = DatabaseAuthBackend(get_async_session)
            registry.register("auth", auth)
            logger.info("provider_registered", name="auth", backend="DatabaseAuthBackend")
        except Exception as exc:
            logger.warning("provider_auth_db_failed_fallback_memory", error=str(exc))
            auth_backend_type = "memory"  # fall through

    if auth_backend_type == "memory":
        from core.adapters import InMemoryAuthBackend
        auth = InMemoryAuthBackend()
        registry.register("auth", auth)
        logger.info("provider_registered", name="auth", backend="InMemoryAuthBackend")

    # --- HITL Queue Backend ---
    hitl_backend_type = os.environ.get("HITL_BACKEND", "memory").lower()
    if hitl_backend_type == "db":
        try:
            from db.engine import get_async_session
            from core.adapters import DatabaseHITLQueue
            hitl = DatabaseHITLQueue(get_async_session)
            registry.register("hitl_queue", hitl)
            logger.info("provider_registered", name="hitl_queue", backend="DatabaseHITLQueue")
        except Exception as exc:
            logger.warning("provider_hitl_db_failed_fallback_memory", error=str(exc))
            hitl_backend_type = "memory"

    if hitl_backend_type == "memory":
        from core.adapters import InMemoryHITLQueue
        hitl = InMemoryHITLQueue()
        registry.register("hitl_queue", hitl)
        logger.info("provider_registered", name="hitl_queue", backend="InMemoryHITLQueue")

    # --- Vector Store ---
    chroma_mode = os.environ.get("CHROMA_MODE", "persistent").lower()
    try:
        import chromadb
        if chroma_mode == "client":
            chroma_host = os.environ.get("CHROMA_HOST", "localhost")
            chroma_port = int(os.environ.get("CHROMA_PORT", "8000"))
            client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
            logger.info("chroma_client_mode", host=chroma_host, port=chroma_port)
        else:
            from data.config import CHROMA_DIR
            client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            logger.info("chroma_persistent_mode", path=str(CHROMA_DIR))

        from core.adapters import ChromaVectorStoreAdapter
        vs = ChromaVectorStoreAdapter(client)
        registry.register("vector_store", vs)
        logger.info("provider_registered", name="vector_store", backend=chroma_mode)
    except Exception as exc:
        logger.warning("provider_vector_store_failed", error=str(exc))

    # --- Rate Limiter Storage ---
    rate_storage = os.environ.get("RATE_LIMIT_STORAGE", "memory").lower()
    if rate_storage == "redis":
        try:
            from core.config import REDIS_URL
            registry.register("rate_limit_storage_uri", REDIS_URL)
            logger.info("provider_registered", name="rate_limit_storage", backend="redis")
        except Exception as exc:
            logger.warning("provider_rate_limit_redis_failed", error=str(exc))
    else:
        logger.info("provider_rate_limit_storage", backend="memory")

    logger.info(
        "bootstrap_complete",
        providers=registry.list_providers(),
    )
    return registry
