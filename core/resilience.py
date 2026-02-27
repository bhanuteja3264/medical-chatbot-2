"""
Resilience primitives — circuit breaker, concurrency limiter, request timeout.

Used across the system to prevent cascade failures under traffic spikes.

Components
----------
* :class:`CircuitBreaker` — trips after *N* consecutive failures;
  half-opens after a cooldown period.
* :class:`ConcurrencyLimiter` — bounded ``asyncio.Semaphore`` wrapper
  with queue-depth monitoring.
* :func:`with_timeout` — decorator adding ``asyncio.wait_for`` to any
  coroutine.
"""

from __future__ import annotations

import asyncio
import functools
import time
from enum import Enum
from typing import Any, Callable, TypeVar

import structlog

logger = structlog.get_logger(__name__)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Circuit Breaker
# ---------------------------------------------------------------------------

class CircuitState(str, Enum):
    CLOSED = "closed"        # Normal operation
    OPEN = "open"            # Failing — reject fast
    HALF_OPEN = "half_open"  # Probing — allow 1 request through


class CircuitBreaker:
    """Trips after *failure_threshold* consecutive failures.

    While **open**, calls raise ``CircuitOpenError`` immediately
    (fail-fast). After *recovery_timeout* seconds the breaker enters
    **half-open** — the next call is allowed through. If it succeeds
    the breaker closes; if it fails, it re-opens.

    Parameters
    ----------
    name:
        Human-readable label (for logs/metrics).
    failure_threshold:
        Consecutive failures before tripping.  Default 5.
    recovery_timeout:
        Seconds to wait before half-opening.  Default 30.
    """

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: float = 0.0
        self._total_trips = 0

    @property
    def state(self) -> CircuitState:
        """Current state, auto-transitioning OPEN → HALF_OPEN on expiry."""
        if self._state == CircuitState.OPEN:
            if time.monotonic() - self._last_failure_time >= self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                logger.info("circuit_half_open", breaker=self.name)
        return self._state

    def record_success(self) -> None:
        """Record a successful call — resets failure count, closes breaker."""
        self._failure_count = 0
        if self._state != CircuitState.CLOSED:
            logger.info("circuit_closed", breaker=self.name)
        self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        """Record a failed call — may trip the breaker."""
        self._failure_count += 1
        self._last_failure_time = time.monotonic()
        if self._failure_count >= self.failure_threshold:
            if self._state != CircuitState.OPEN:
                self._total_trips += 1
                logger.warning(
                    "circuit_open",
                    breaker=self.name,
                    failures=self._failure_count,
                    total_trips=self._total_trips,
                )
            self._state = CircuitState.OPEN

    def raise_if_open(self) -> None:
        """Raise :class:`CircuitOpenError` if the breaker is open."""
        if self.state == CircuitState.OPEN:
            raise CircuitOpenError(self.name)

    @property
    def metrics(self) -> dict[str, Any]:
        """Snapshot for monitoring."""
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self._failure_count,
            "total_trips": self._total_trips,
        }


class CircuitOpenError(Exception):
    """Raised when a circuit breaker is open — caller should fail fast."""

    def __init__(self, breaker_name: str) -> None:
        self.breaker_name = breaker_name
        super().__init__(f"Circuit breaker '{breaker_name}' is OPEN — failing fast")


# ---------------------------------------------------------------------------
# Concurrency Limiter
# ---------------------------------------------------------------------------

class ConcurrencyLimiter:
    """Bounded async semaphore with queue-depth tracking.

    Prevents unbounded thread/coroutine spawns under load.  If *max_waiters*
    is reached, new callers get ``ConcurrencyExceededError`` immediately
    instead of accumulating in the queue.

    Parameters
    ----------
    name:
        Label for logging/metrics.
    max_concurrent:
        Max simultaneous coroutines allowed inside.
    max_waiters:
        Max callers waiting for a slot before rejecting.  ``0`` = unlimited.
    """

    def __init__(
        self,
        name: str,
        max_concurrent: int,
        *,
        max_waiters: int = 0,
    ) -> None:
        self.name = name
        self.max_concurrent = max_concurrent
        self.max_waiters = max_waiters
        self._sem = asyncio.Semaphore(max_concurrent)
        self._waiting = 0
        self._active = 0

    async def __aenter__(self) -> "ConcurrencyLimiter":
        if self.max_waiters and self._waiting >= self.max_waiters:
            raise ConcurrencyExceededError(self.name, self._waiting)
        self._waiting += 1
        try:
            await self._sem.acquire()
        finally:
            self._waiting -= 1
        self._active += 1
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self._active -= 1
        self._sem.release()

    @property
    def metrics(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "active": self._active,
            "waiting": self._waiting,
            "max_concurrent": self.max_concurrent,
        }


class ConcurrencyExceededError(Exception):
    """Raised when too many callers are queued behind a limiter."""

    def __init__(self, limiter_name: str, waiting: int) -> None:
        self.limiter_name = limiter_name
        super().__init__(
            f"Concurrency limiter '{limiter_name}' queue full ({waiting} waiting)"
        )


# ---------------------------------------------------------------------------
# Timeout decorator
# ---------------------------------------------------------------------------

def with_timeout(seconds: float):
    """Decorator: wraps an async function with ``asyncio.wait_for``.

    Usage::

        @with_timeout(30)
        async def slow_call():
            ...
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            return await asyncio.wait_for(fn(*args, **kwargs), timeout=seconds)

        return wrapper

    return decorator
