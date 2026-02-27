"""
Tests for provider protocols, adapters, and bootstrap.

Validates:
- Protocol compliance for all concrete adapters
- InMemoryAuthBackend CRUD operations
- InMemoryHITLQueue lifecycle
- ChromaVectorStoreAdapter operations
- ProviderRegistry singleton behavior
- Bootstrap auto-configuration
"""

from __future__ import annotations

import asyncio
import pytest

from core.providers import (
    AuthBackend,
    CacheBackend,
    EpisodicStore,
    HITLQueueBackend,
    LLMProvider,
    ProviderRegistry,
    RateLimiterBackend,
    VectorStoreProvider,
)
from core.adapters import (
    InMemoryAuthBackend,
    InMemoryHITLQueue,
    ChromaVectorStoreAdapter,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run(coro):
    """Run an async coroutine synchronously."""
    return asyncio.get_event_loop().run_until_complete(coro)


# ---------------------------------------------------------------------------
# Protocol compliance
# ---------------------------------------------------------------------------


class TestProtocolCompliance:
    """Verify concrete adapters satisfy their protocol contracts."""

    def test_in_memory_auth_is_auth_backend(self):
        backend = InMemoryAuthBackend()
        assert isinstance(backend, AuthBackend)

    def test_in_memory_hitl_is_hitl_queue(self):
        queue = InMemoryHITLQueue()
        assert isinstance(queue, HITLQueueBackend)

    def test_hf_llm_is_llm_provider(self):
        """HFInferenceAPILLM should satisfy LLMProvider protocol."""
        from core.model import HFInferenceAPILLM
        # Just check the class has the right methods
        assert hasattr(HFInferenceAPILLM, "invoke")
        assert hasattr(HFInferenceAPILLM, "ainvoke")


# ---------------------------------------------------------------------------
# ProviderRegistry
# ---------------------------------------------------------------------------


class TestProviderRegistry:
    """Provider registry singleton behavior."""

    def setup_method(self):
        ProviderRegistry.reset()

    def teardown_method(self):
        ProviderRegistry.reset()

    def test_singleton(self):
        r1 = ProviderRegistry()
        r2 = ProviderRegistry()
        assert r1 is r2

    def test_register_and_get(self):
        reg = ProviderRegistry()
        reg.register("test", "hello")
        assert reg.get("test") == "hello"

    def test_get_missing_raises(self):
        reg = ProviderRegistry()
        with pytest.raises(KeyError, match="No provider registered"):
            reg.get("nonexistent")

    def test_has(self):
        reg = ProviderRegistry()
        assert not reg.has("foo")
        reg.register("foo", 42)
        assert reg.has("foo")

    def test_list_providers(self):
        reg = ProviderRegistry()
        reg.register("a", 1)
        reg.register("b", 2)
        assert set(reg.list_providers()) == {"a", "b"}

    def test_reset(self):
        reg = ProviderRegistry()
        reg.register("x", 99)
        ProviderRegistry.reset()
        reg2 = ProviderRegistry()
        assert not reg2.has("x")


# ---------------------------------------------------------------------------
# InMemoryAuthBackend
# ---------------------------------------------------------------------------


class TestInMemoryAuthBackend:
    """In-memory auth backend CRUD."""

    def test_create_and_get_user(self):
        backend = InMemoryAuthBackend()
        user = run(backend.create_user("Alice@Test.com", "hash123", "clinician"))
        assert user["email"] == "alice@test.com"
        assert user["role"] == "clinician"
        assert user["api_key"].startswith("mak_")

        # Retrieve by email
        fetched = run(backend.get_user_by_email("Alice@Test.com"))
        assert fetched is not None
        assert fetched["email"] == "alice@test.com"

        # Retrieve by ID
        fetched2 = run(backend.get_user_by_id(user["user_id"]))
        assert fetched2 is not None
        assert fetched2["user_id"] == user["user_id"]

    def test_duplicate_email_raises(self):
        backend = InMemoryAuthBackend()
        run(backend.create_user("dup@test.com", "hash", "clinician"))
        with pytest.raises(ValueError, match="already registered"):
            run(backend.create_user("dup@test.com", "hash2", "admin"))

    def test_get_nonexistent_returns_none(self):
        backend = InMemoryAuthBackend()
        assert run(backend.get_user_by_email("no@one.com")) is None
        assert run(backend.get_user_by_id("fake-id")) is None

    def test_update_user(self):
        backend = InMemoryAuthBackend()
        user = run(backend.create_user("u@t.com", "h", "clinician"))
        run(backend.update_user(user["user_id"], role="admin"))
        updated = run(backend.get_user_by_id(user["user_id"]))
        assert updated["role"] == "admin"

    def test_failed_login_tracking(self):
        backend = InMemoryAuthBackend()
        user = run(backend.create_user("fail@t.com", "h", "clinician"))
        uid = user["user_id"]

        count = run(backend.record_failed_login(uid))
        assert count == 1
        count = run(backend.record_failed_login(uid))
        assert count == 2

        run(backend.clear_failed_logins(uid))
        count = run(backend.record_failed_login(uid))
        assert count == 1  # reset

    def test_account_lockout(self):
        import time
        backend = InMemoryAuthBackend()
        user = run(backend.create_user("lock@t.com", "h", "clinician"))
        uid = user["user_id"]

        # Not locked initially
        locked, remaining = run(backend.is_locked(uid))
        assert not locked

        # Lock for 10 seconds
        run(backend.lock_account(uid, time.time() + 10))
        locked, remaining = run(backend.is_locked(uid))
        assert locked
        assert remaining > 0

    def test_api_key_lookup(self):
        import hashlib
        backend = InMemoryAuthBackend()
        user = run(backend.create_user("key@t.com", "h", "clinician"))
        key = user["api_key"]
        key_hash = hashlib.sha256(key.encode()).hexdigest()
        found = run(backend.get_user_by_api_key(key_hash))
        assert found is not None
        assert found["email"] == "key@t.com"

        # Bad key
        assert run(backend.get_user_by_api_key("badhash")) is None


# ---------------------------------------------------------------------------
# InMemoryHITLQueue
# ---------------------------------------------------------------------------


class TestInMemoryHITLQueue:
    """In-memory HITL queue lifecycle."""

    def test_enqueue_and_get_pending(self):
        q = InMemoryHITLQueue()
        rid = run(q.enqueue({"query": "test?", "response": "answer"}))
        assert rid.startswith("review_")

        pending = run(q.get_pending())
        assert len(pending) == 1
        assert pending[0]["query"] == "test?"

    def test_complete_removes_from_pending(self):
        q = InMemoryHITLQueue()
        rid = run(q.enqueue({"query": "q1"}))
        run(q.complete(rid, "approved", notes="LGTM"))

        pending = run(q.get_pending())
        assert len(pending) == 0

    def test_count_pending(self):
        q = InMemoryHITLQueue()
        assert run(q.count_pending()) == 0
        run(q.enqueue({"query": "q1"}))
        run(q.enqueue({"query": "q2"}))
        assert run(q.count_pending()) == 2

    def test_priority_ordering(self):
        q = InMemoryHITLQueue()
        run(q.enqueue({"query": "low"}, priority=1))
        run(q.enqueue({"query": "high"}, priority=10))
        run(q.enqueue({"query": "mid"}, priority=5))

        pending = run(q.get_pending())
        assert pending[0]["query"] == "high"
        assert pending[1]["query"] == "mid"
        assert pending[2]["query"] == "low"


# ---------------------------------------------------------------------------
# ChromaVectorStoreAdapter (mock client)
# ---------------------------------------------------------------------------


class MockCollection:
    """Minimal mock for chromadb.Collection."""

    def __init__(self, name: str):
        self.name = name
        self._data: dict[str, dict] = {}

    def add(self, ids, documents, metadatas=None):
        for i, doc_id in enumerate(ids):
            self._data[doc_id] = {
                "document": documents[i] if documents else "",
                "metadata": metadatas[i] if metadatas else {},
            }

    def query(self, query_texts, n_results=10):
        items = list(self._data.items())[:n_results]
        return {
            "ids": [[k for k, _ in items]],
            "documents": [[v["document"] for _, v in items]],
            "metadatas": [[v["metadata"] for _, v in items]],
            "distances": [[0.1 * i for i in range(len(items))]],
        }


class MockChromaClient:
    """Minimal mock for chromadb.Client."""

    def __init__(self):
        self._collections: dict[str, MockCollection] = {}

    def get_or_create_collection(self, name: str) -> MockCollection:
        if name not in self._collections:
            self._collections[name] = MockCollection(name)
        return self._collections[name]

    def get_collection(self, name: str) -> MockCollection:
        if name not in self._collections:
            raise ValueError(f"Collection '{name}' not found")
        return self._collections[name]

    def delete_collection(self, name: str):
        self._collections.pop(name, None)

    def list_collections(self):
        return list(self._collections.values())


class TestChromaVectorStoreAdapter:
    """ChromaDB adapter via mock client."""

    def test_add_and_query(self):
        client = MockChromaClient()
        adapter = ChromaVectorStoreAdapter(client)

        count = adapter.add_documents(
            [
                {"id": "d1", "text": "Sepsis diagnosis", "metadata": {"type": "icd"}},
                {"id": "d2", "text": "Heart failure", "metadata": {"type": "icd"}},
            ],
            collection="test_coll",
        )
        assert count == 2

        results = adapter.query("sepsis", "test_coll", top_k=5)
        assert len(results) == 2
        assert results[0]["id"] == "d1"
        assert results[0]["text"] == "Sepsis diagnosis"

    def test_query_missing_collection(self):
        client = MockChromaClient()
        adapter = ChromaVectorStoreAdapter(client)
        results = adapter.query("test", "nonexistent")
        assert results == []

    def test_delete_collection(self):
        client = MockChromaClient()
        adapter = ChromaVectorStoreAdapter(client)
        adapter.add_documents([{"id": "x", "text": "t"}], "to_delete")
        assert "to_delete" in adapter.list_collections()
        adapter.delete_collection("to_delete")
        assert "to_delete" not in adapter.list_collections()

    def test_list_collections(self):
        client = MockChromaClient()
        adapter = ChromaVectorStoreAdapter(client)
        adapter.add_documents([{"id": "1", "text": "a"}], "coll1")
        adapter.add_documents([{"id": "2", "text": "b"}], "coll2")
        names = adapter.list_collections()
        assert set(names) == {"coll1", "coll2"}


# ---------------------------------------------------------------------------
# Config vars exist
# ---------------------------------------------------------------------------


class TestScalabilityConfig:
    """Verify new config variables are accessible."""

    def test_config_vars_exist(self):
        from core.config import (
            AUTH_BACKEND,
            HITL_BACKEND,
            CHROMA_MODE,
            CHROMA_HOST,
            CHROMA_PORT,
            RATE_LIMIT_STORAGE,
            API_WORKERS,
        )
        # Defaults
        assert AUTH_BACKEND == "memory"
        assert HITL_BACKEND == "memory"
        assert CHROMA_MODE == "persistent"
        assert CHROMA_HOST == "localhost"
        assert isinstance(CHROMA_PORT, int)
        assert RATE_LIMIT_STORAGE == "memory"
        assert isinstance(API_WORKERS, int)


# ── Resilience primitives ──────────────────────────────────────────────


class TestCircuitBreaker:
    """Circuit breaker state machine."""

    def test_starts_closed(self):
        from core.resilience import CircuitBreaker, CircuitState
        cb = CircuitBreaker("test", failure_threshold=3, recovery_timeout=1)
        assert cb.state == CircuitState.CLOSED

    def test_trips_after_threshold(self):
        from core.resilience import CircuitBreaker, CircuitState, CircuitOpenError
        cb = CircuitBreaker("test", failure_threshold=3, recovery_timeout=60)
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CircuitState.CLOSED
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        with pytest.raises(CircuitOpenError):
            cb.raise_if_open()

    def test_resets_on_success(self):
        from core.resilience import CircuitBreaker, CircuitState
        cb = CircuitBreaker("test", failure_threshold=2, recovery_timeout=60)
        cb.record_failure()
        cb.record_success()
        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 0

    def test_half_open_after_timeout(self):
        from core.resilience import CircuitBreaker, CircuitState
        import time as _time
        cb = CircuitBreaker("test", failure_threshold=1, recovery_timeout=0.1)
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        _time.sleep(0.15)
        assert cb.state == CircuitState.HALF_OPEN

    def test_metrics(self):
        from core.resilience import CircuitBreaker
        cb = CircuitBreaker("metrics_test", failure_threshold=5)
        m = cb.metrics
        assert m["name"] == "metrics_test"
        assert m["state"] == "closed"
        assert m["failure_count"] == 0


class TestConcurrencyLimiter:
    """Bounded async semaphore with queue tracking."""

    def _run(self, coro):
        return asyncio.get_event_loop().run_until_complete(coro)

    def test_limits_concurrent(self):
        from core.resilience import ConcurrencyLimiter

        async def _test():
            lim = ConcurrencyLimiter("test", max_concurrent=2)
            async with lim:
                assert lim._active == 1
                async with lim:
                    assert lim._active == 2
            assert lim._active == 0

        self._run(_test())

    def test_metrics(self):
        from core.resilience import ConcurrencyLimiter

        async def _test():
            lim = ConcurrencyLimiter("m", max_concurrent=5)
            m = lim.metrics
            assert m["name"] == "m"
            assert m["max_concurrent"] == 5
            assert m["active"] == 0

        self._run(_test())


class TestWithTimeout:
    """Timeout decorator for async functions."""

    def _run(self, coro):
        return asyncio.get_event_loop().run_until_complete(coro)

    def test_completes_within_timeout(self):
        from core.resilience import with_timeout

        @with_timeout(5.0)
        async def fast():
            return "ok"

        result = self._run(fast())
        assert result == "ok"

    def test_raises_on_timeout(self):
        from core.resilience import with_timeout

        @with_timeout(0.05)
        async def slow():
            await asyncio.sleep(10)

        with pytest.raises(asyncio.TimeoutError):
            self._run(slow())


class TestWorkingMemoryTTL:
    """WorkingMemory fallback dict enforces TTL and max keys."""

    def test_fallback_dict_ttl_expiry(self):
        import time as _time
        from memory.working_memory import WorkingMemory
        wm = WorkingMemory("ttl_test", ttl=1)
        wm._redis = None  # force dict fallback
        wm.set("k", {"v": 1})
        assert wm.get("k") == {"v": 1}
        _time.sleep(1.1)
        assert wm.get("k") is None  # expired

    def test_fallback_dict_max_keys_eviction(self):
        from memory.working_memory import WorkingMemory
        wm = WorkingMemory("evict_test", ttl=600, max_fallback_keys=3)
        wm._redis = None
        wm.set("a", 1)
        wm.set("b", 2)
        wm.set("c", 3)
        # 4th key should evict oldest
        wm.set("d", 4)
        assert len(wm._fallback) <= 3
        assert wm.get("d") == 4


class TestResilienceConfig:
    """Verify resilience config variables exist with correct types."""

    def test_resilience_config_vars(self):
        from core.config import (
            LLM_TIMEOUT_SECONDS,
            LLM_CB_FAILURE_THRESHOLD,
            LLM_CB_RECOVERY_SECONDS,
            LLM_MAX_CONCURRENT,
            LLM_MAX_WAITERS,
            PIPELINE_TIMEOUT_SECONDS,
            REFLECTION_TIMEOUT_SECONDS,
            REDIS_RECHECK_INTERVAL,
            WM_FALLBACK_MAX_KEYS,
        )
        assert isinstance(LLM_TIMEOUT_SECONDS, float)
        assert LLM_TIMEOUT_SECONDS > 0
        assert isinstance(LLM_CB_FAILURE_THRESHOLD, int)
        assert isinstance(LLM_CB_RECOVERY_SECONDS, float)
        assert isinstance(LLM_MAX_CONCURRENT, int)
        assert isinstance(LLM_MAX_WAITERS, int)
        assert isinstance(PIPELINE_TIMEOUT_SECONDS, float)
        assert isinstance(REFLECTION_TIMEOUT_SECONDS, float)
        assert isinstance(REDIS_RECHECK_INTERVAL, int)
        assert isinstance(WM_FALLBACK_MAX_KEYS, int)
