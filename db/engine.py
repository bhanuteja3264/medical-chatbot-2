"""
Database engine and session management.

Provides:
- Async SQLAlchemy engine with connection pooling
- Async session factory
- Database initialization (create tables)

Supports PostgreSQL (production) and SQLite (dev/test) via DATABASE_URL.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from db.models import Base

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_DEFAULT_DB_URL = "sqlite+aiosqlite:///data/medical_ai.db"

# Use DATABASE_URL env var for production (PostgreSQL)
# Fallback to SQLite for local development
DATABASE_URL = os.getenv("DATABASE_URL", _DEFAULT_DB_URL)

# Connection pool settings (PostgreSQL only; SQLite ignores these)
_POOL_SIZE = int(os.getenv("DB_POOL_SIZE", "5"))
_MAX_OVERFLOW = int(os.getenv("DB_MAX_OVERFLOW", "10"))
_POOL_TIMEOUT = int(os.getenv("DB_POOL_TIMEOUT", "30"))
_POOL_RECYCLE = int(os.getenv("DB_POOL_RECYCLE", "1800"))  # 30 min

# ---------------------------------------------------------------------------
# Engine singleton
# ---------------------------------------------------------------------------

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    """Return the async SQLAlchemy engine, creating it on first call.

    For PostgreSQL URLs, configures connection pooling.
    For SQLite URLs, uses NullPool (no pooling).
    """
    global _engine

    if _engine is not None:
        return _engine

    url = DATABASE_URL

    # Normalize postgres:// → postgresql+asyncpg://
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+asyncpg://", 1)
    elif url.startswith("postgresql://") and "+asyncpg" not in url:
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)

    is_sqlite = "sqlite" in url

    if is_sqlite:
        from sqlalchemy.pool import StaticPool

        _engine = create_async_engine(
            url,
            echo=os.getenv("DB_ECHO", "").lower() == "true",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        logger.info("db_engine_created", backend="sqlite", url=url)
    else:
        _engine = create_async_engine(
            url,
            echo=os.getenv("DB_ECHO", "").lower() == "true",
            pool_size=_POOL_SIZE,
            max_overflow=_MAX_OVERFLOW,
            pool_timeout=_POOL_TIMEOUT,
            pool_recycle=_POOL_RECYCLE,
            pool_pre_ping=True,  # verify connections before use
        )
        logger.info(
            "db_engine_created",
            backend="postgresql",
            pool_size=_POOL_SIZE,
            max_overflow=_MAX_OVERFLOW,
        )

    return _engine


def _get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return the async session factory, creating it on first call."""
    global _session_factory

    if _session_factory is not None:
        return _session_factory

    _session_factory = async_sessionmaker(
        bind=get_engine(),
        class_=AsyncSession,
        expire_on_commit=False,
    )
    return _session_factory


@asynccontextmanager
async def get_async_session() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session with automatic commit/rollback.

    Usage::

        async with get_async_session() as session:
            result = await session.execute(select(User))
            users = result.scalars().all()
    """
    factory = _get_session_factory()
    session = factory()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


async def init_db() -> None:
    """Create all tables if they don't exist.

    Safe to call multiple times — uses CREATE TABLE IF NOT EXISTS.
    """
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("db_tables_created", tables=len(Base.metadata.tables))


async def close_db() -> None:
    """Dispose of the engine and release all connections."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        logger.info("db_engine_disposed")
