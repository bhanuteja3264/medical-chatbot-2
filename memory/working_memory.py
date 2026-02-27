"""
Working Memory – Tier 1.

Session-scoped key/value scratchpad backed by **Redis** (with an
in-process dict fallback when Redis is unavailable).

Every agent gets its own :class:`WorkingMemory` instance namespaced by
``agent_id``.  Keys expire after ``ttl`` seconds (default 600 = 10 min).
"""

from __future__ import annotations

import json
import time
from typing import Any

import structlog

from core.config import REDIS_URL

logger = structlog.get_logger(__name__)

_DEFAULT_TTL = 600  # 10 minutes

# Module-level flag with periodic re-check instead of sticky failure
_REDIS_AVAILABLE: bool | None = None  # None = unknown, True/False = tested
_REDIS_LAST_CHECK: float = 0.0       # monotonic timestamp of last check


class WorkingMemory:
    """Short-term scratchpad for the current conversation / task.

    Parameters
    ----------
    agent_id:
        Namespace prefix — isolates data per agent.
    ttl:
        Time-to-live in seconds for each key (default 10 min).
    """

    def __init__(self, agent_id: str, *, ttl: int = _DEFAULT_TTL, max_fallback_keys: int | None = None) -> None:
        self.agent_id = agent_id
        self.ttl = ttl
        self._redis: Any | None = None
        # Dict fallback stores (value, expiry_time) tuples for TTL enforcement
        self._fallback: dict[str, tuple[str, float]] = {}
        self._prefix = f"wm:{agent_id}:"
        # Max keys before eviction (prevents OOM)
        if max_fallback_keys is not None:
            self._max_keys = max_fallback_keys
        else:
            from core.config import WM_FALLBACK_MAX_KEYS
            self._max_keys = WM_FALLBACK_MAX_KEYS
        self._connect()

    # -- Redis connection with periodic re-check -------------------------

    def _connect(self) -> None:
        global _REDIS_AVAILABLE, _REDIS_LAST_CHECK

        now = time.monotonic()
        from core.config import REDIS_RECHECK_INTERVAL

        # If Redis was previously unavailable, re-check periodically
        if _REDIS_AVAILABLE is False:
            if (now - _REDIS_LAST_CHECK) < REDIS_RECHECK_INTERVAL:
                self._redis = None
                return
            # Enough time passed — try again
            logger.info("working_memory_redis_recheck", agent=self.agent_id)

        try:
            import redis
            import concurrent.futures

            client = redis.Redis.from_url(
                REDIS_URL,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(client.ping)
                future.result(timeout=3)

            self._redis = client
            _REDIS_AVAILABLE = True
            _REDIS_LAST_CHECK = now
            if _REDIS_AVAILABLE is not True:
                logger.info("working_memory_redis_recovered", agent=self.agent_id)
            else:
                logger.info("working_memory_redis_ok", agent=self.agent_id)
        except Exception:
            self._redis = None
            _REDIS_AVAILABLE = False
            _REDIS_LAST_CHECK = now
            logger.warning(
                "working_memory_redis_fallback",
                agent=self.agent_id,
                reason="Redis unavailable – using in-process dict",
            )

    # -- Public API -------------------------------------------------------

    def set(self, key: str, value: Any) -> None:
        """Store *value* (JSON-serialisable) under *key*."""
        full_key = self._prefix + key
        payload = json.dumps(value, default=str)
        if self._redis is not None:
            try:
                self._redis.setex(full_key, self.ttl, payload)
                return
            except Exception:
                pass
        # Dict fallback with TTL + bounded size
        expiry = time.time() + self.ttl
        if len(self._fallback) >= self._max_keys:
            self._evict_expired()
        # If still full after eviction, drop oldest entry
        if len(self._fallback) >= self._max_keys:
            oldest_key = min(self._fallback, key=lambda k: self._fallback[k][1])
            del self._fallback[oldest_key]
        self._fallback[full_key] = (payload, expiry)

    def get(self, key: str) -> Any | None:
        """Retrieve value for *key*, or ``None`` if missing / expired."""
        full_key = self._prefix + key
        if self._redis is not None:
            try:
                raw = self._redis.get(full_key)
                if raw is not None:
                    return json.loads(raw)
                return None
            except Exception:
                pass
        entry = self._fallback.get(full_key)
        if entry is None:
            return None
        payload, expiry = entry
        if time.time() > expiry:
            # Expired — clean up
            del self._fallback[full_key]
            return None
        return json.loads(payload)

    def delete(self, key: str) -> None:
        """Remove *key*."""
        full_key = self._prefix + key
        if self._redis is not None:
            try:
                self._redis.delete(full_key)
                return
            except Exception:
                pass
        self._fallback.pop(full_key, None)

    def clear_session(self) -> None:
        """Remove **all** keys for this agent."""
        if self._redis is not None:
            try:
                keys = list(self._redis.scan_iter(match=f"{self._prefix}*"))
                if keys:
                    self._redis.delete(*keys)
                return
            except Exception:
                pass
        to_del = [k for k in self._fallback if k.startswith(self._prefix)]
        for k in to_del:
            del self._fallback[k]

    # -- Internal helpers ------------------------------------------------

    def _evict_expired(self) -> None:
        """Remove expired entries from the dict fallback."""
        now = time.time()
        expired = [k for k, (_, exp) in self._fallback.items() if now > exp]
        for k in expired:
            del self._fallback[k]
