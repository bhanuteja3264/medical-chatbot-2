"""
Provider Protocols — Swappable Backend Abstractions.

Defines runtime-checkable Protocol classes for every major infrastructure
component.  Business logic codes against these protocols, not concrete
implementations, enabling zero-lock-in swaps at the configuration level.

Addressing 100k-user scale:
- LLMProvider: swap HF Inference → vLLM / OpenAI / Bedrock
- VectorStoreProvider: swap ChromaDB → pgvector / Pinecone / Weaviate
- AuthBackend: swap in-memory → DB-backed / Auth0 / Keycloak
- CacheBackend: swap in-memory dict → Redis / Memcached / Valkey
- EpisodicStore: swap JSONL → database / object storage
- HITLBackend: swap in-memory list → database-backed queue

Usage::

    from core.providers import LLMProvider

    def my_function(llm: LLMProvider) -> str:
        return llm.invoke("What is sepsis?")
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable


# ---------------------------------------------------------------------------
# LLM Provider Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal contract for any LLM backend.

    Implementations:
    - HFInferenceAPILLM (current)
    - OpenAILLM (future)
    - VLLMProvider (future)
    - BedrockLLM (future)
    """

    def invoke(self, prompt: str, **kwargs: Any) -> str:
        """Synchronous inference — returns generated text."""
        ...

    async def ainvoke(self, prompt: str, **kwargs: Any) -> str:
        """Async inference — returns generated text."""
        ...


# ---------------------------------------------------------------------------
# Vector Store Provider Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class VectorStoreProvider(Protocol):
    """Minimal contract for any vector store backend.

    Implementations:
    - ChromaVectorStoreAdapter (current)
    - PGVectorAdapter (future)
    - PineconeAdapter (future)
    """

    def add_documents(
        self,
        documents: Sequence[dict[str, Any]],
        collection: str,
    ) -> int:
        """Index documents into a named collection. Returns count added."""
        ...

    def query(
        self,
        query_text: str,
        collection: str,
        *,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k relevant documents from a collection."""
        ...

    def delete_collection(self, collection: str) -> None:
        """Delete a named collection and all its data."""
        ...

    def list_collections(self) -> list[str]:
        """List all available collection names."""
        ...


# ---------------------------------------------------------------------------
# Auth Backend Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class AuthBackend(Protocol):
    """Minimal contract for user authentication storage.

    Implementations:
    - InMemoryAuthBackend (current dev)
    - DatabaseAuthBackend (production)
    - OIDCAuthBackend (future — Auth0, Keycloak)
    """

    async def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        """Retrieve user record by email. Returns None if not found."""
        ...

    async def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        """Retrieve user record by ID. Returns None if not found."""
        ...

    async def create_user(
        self,
        email: str,
        password_hash: str,
        role: str,
        **extra: Any,
    ) -> dict[str, Any]:
        """Create a new user. Returns the user record dict."""
        ...

    async def update_user(self, user_id: str, **fields: Any) -> None:
        """Update fields on a user record."""
        ...

    async def get_user_by_api_key(self, key_hash: str) -> dict[str, Any] | None:
        """Look up user by hashed API key. Returns None if not found."""
        ...

    async def record_failed_login(self, user_id: str) -> int:
        """Increment failed login count. Returns new count."""
        ...

    async def clear_failed_logins(self, user_id: str) -> None:
        """Reset failed login counter on successful login."""
        ...

    async def lock_account(self, user_id: str, until_timestamp: float) -> None:
        """Lock the account until a given Unix timestamp."""
        ...

    async def is_locked(self, user_id: str) -> tuple[bool, float]:
        """Check if account is locked. Returns (is_locked, remaining_seconds)."""
        ...


# ---------------------------------------------------------------------------
# Cache Backend Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class CacheBackend(Protocol):
    """Minimal contract for a key-value cache (working memory).

    Implementations:
    - RedisCacheBackend (current, when available)
    - InMemoryCacheBackend (current fallback)
    - MemcachedBackend (future)
    """

    def get(self, key: str) -> Any | None:
        """Retrieve a value by key. Returns None if missing/expired."""
        ...

    def set(self, key: str, value: Any, *, ttl: int | None = None) -> None:
        """Store a value with optional TTL in seconds."""
        ...

    def delete(self, key: str) -> None:
        """Remove a key."""
        ...

    def exists(self, key: str) -> bool:
        """Check if a key exists and is not expired."""
        ...


# ---------------------------------------------------------------------------
# Episodic Store Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class EpisodicStore(Protocol):
    """Minimal contract for episodic (conversation history) storage.

    Implementations:
    - JSONLEpisodicStore (current)
    - DatabaseEpisodicStore (future — uses Conversation table)
    - S3EpisodicStore (future)
    """

    def store_conversation(
        self,
        session_id: str,
        patient_id: str,
        messages: list[dict[str, str]],
    ) -> None:
        """Persist a conversation's messages."""
        ...

    def recall(
        self,
        patient_id: str,
        *,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Retrieve recent conversations for a patient."""
        ...


# ---------------------------------------------------------------------------
# HITL Queue Backend Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class HITLQueueBackend(Protocol):
    """Minimal contract for HITL review queue storage.

    Implementations:
    - InMemoryHITLQueue (current)
    - DatabaseHITLQueue (uses HITLReview table)
    - MessageQueueHITLBackend (future — RabbitMQ, SQS)
    """

    async def enqueue(
        self,
        item: dict[str, Any],
        *,
        priority: int = 0,
    ) -> str:
        """Add an item for review. Returns review ID."""
        ...

    async def get_pending(self, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve pending review items."""
        ...

    async def complete(
        self,
        review_id: str,
        status: str,
        *,
        notes: str | None = None,
    ) -> None:
        """Mark a review item as completed."""
        ...

    async def count_pending(self) -> int:
        """Count of items awaiting review."""
        ...


# ---------------------------------------------------------------------------
# Rate Limiter Backend Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class RateLimiterBackend(Protocol):
    """Minimal contract for distributed rate limiting storage.

    Implementations:
    - InMemoryRateLimiter (current)
    - RedisRateLimiter (production)
    """

    def hit(self, key: str, *, limit: int, window_seconds: int) -> bool:
        """Record a hit and return True if under limit, False if exceeded."""
        ...

    def reset(self, key: str) -> None:
        """Reset the counter for a key."""
        ...


# ---------------------------------------------------------------------------
# Provider Registry — factory-based instantiation
# ---------------------------------------------------------------------------


class ProviderRegistry:
    """Singleton registry that maps protocol names to concrete implementations.

    Configure once at startup; components retrieve backends by protocol name.

    Usage::

        registry = ProviderRegistry()
        registry.register("llm", my_hf_llm_instance)
        registry.register("vector_store", my_chroma_adapter)

        llm = registry.get("llm")  # returns the registered LLMProvider
    """

    _instance: ProviderRegistry | None = None

    def __new__(cls) -> ProviderRegistry:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._providers = {}
        return cls._instance

    def register(self, name: str, provider: Any) -> None:
        """Register a provider instance under a protocol name."""
        self._providers[name] = provider

    def get(self, name: str) -> Any:
        """Retrieve a registered provider. Raises KeyError if not found."""
        if name not in self._providers:
            raise KeyError(
                f"No provider registered for '{name}'. "
                f"Available: {list(self._providers.keys())}"
            )
        return self._providers[name]

    def has(self, name: str) -> bool:
        """Check if a provider is registered."""
        return name in self._providers

    def list_providers(self) -> list[str]:
        """List all registered provider names."""
        return list(self._providers.keys())

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton — useful for testing."""
        cls._instance = None
