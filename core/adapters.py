"""
Concrete adapters for provider protocols.

Each adapter wraps an existing backend (ChromaDB, in-memory auth, JSONL, etc.)
to satisfy the corresponding protocol from ``core.providers``.

This module also provides a ``DatabaseAuthBackend`` that wires the
existing ``AuthManager`` operations through ``UserRepository``, solving
the #1 horizontal scaling blocker (in-memory auth state).

Usage::

    from core.adapters import DatabaseAuthBackend, ChromaVectorStoreAdapter
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

import structlog

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# DatabaseAuthBackend — wires auth to UserRepository
# ---------------------------------------------------------------------------


class DatabaseAuthBackend:
    """Auth backend backed by the SQL database via UserRepository.

    Replaces the in-memory dicts in ``AuthManager`` with persistent,
    multi-process-safe database storage.

    Parameters
    ----------
    session_factory:
        Callable that returns an ``AsyncSession`` (e.g. ``get_async_session``).
    """

    def __init__(self, session_factory: Any) -> None:
        self._session_factory = session_factory

    async def _get_repos(self) -> tuple[Any, Any, Any]:
        """Return (session, UserRepository, UserAPIKeyRepository)."""
        from db.repositories import UserRepository, UserAPIKeyRepository
        session = self._session_factory()
        return session, UserRepository(session), UserAPIKeyRepository(session)

    async def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        session, repo, _ = await self._get_repos()
        try:
            user = await repo.get_by_email(email.lower().strip())
            if not user:
                return None
            return self._user_to_dict(user)
        finally:
            await session.close()

    async def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        session, repo, _ = await self._get_repos()
        try:
            user = await repo.get(user_id)
            if not user:
                return None
            return self._user_to_dict(user)
        finally:
            await session.close()

    async def create_user(
        self,
        email: str,
        password_hash: str,
        role: str,
        **extra: Any,
    ) -> dict[str, Any]:
        session, repo, key_repo = await self._get_repos()
        try:
            user = await repo.create(
                email=email.lower().strip(),
                display_name=extra.get("display_name", email.split("@")[0]),
                password_hash=password_hash,
                role=role,
            )

            # Generate and store API key
            api_key_raw = f"mak_{secrets.token_hex(24)}"
            key_hash = hashlib.sha256(api_key_raw.encode()).hexdigest()
            await key_repo.create(
                user_id=user.id,
                key_hash=key_hash,
                key_prefix=api_key_raw[:8],
                label="auto-generated",
            )

            await session.commit()
            result = self._user_to_dict(user)
            result["api_key"] = api_key_raw
            return result
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    async def update_user(self, user_id: str, **fields: Any) -> None:
        session, repo, _ = await self._get_repos()
        try:
            from sqlalchemy import update
            from db.models import User
            if fields:
                await session.execute(
                    update(User).where(User.id == user_id).values(**fields)
                )
                await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    async def get_user_by_api_key(self, key_hash: str) -> dict[str, Any] | None:
        session, repo, key_repo = await self._get_repos()
        try:
            api_key_record = await key_repo.get_by_hash(key_hash)
            if not api_key_record:
                return None
            user = await repo.get(api_key_record.user_id)
            if not user:
                return None
            return self._user_to_dict(user)
        finally:
            await session.close()

    async def record_failed_login(self, user_id: str) -> int:
        session, repo, _ = await self._get_repos()
        try:
            count = await repo.record_failed_login(user_id)
            await session.commit()
            return count
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    async def clear_failed_logins(self, user_id: str) -> None:
        session, repo, _ = await self._get_repos()
        try:
            await repo.record_login(user_id)
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    async def lock_account(self, user_id: str, until_timestamp: float) -> None:
        session, repo, _ = await self._get_repos()
        try:
            dt = datetime.fromtimestamp(until_timestamp, tz=timezone.utc)
            await repo.lock_user(user_id, dt)
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    async def is_locked(self, user_id: str) -> tuple[bool, float]:
        session, repo, _ = await self._get_repos()
        try:
            user = await repo.get(user_id)
            if not user or not user.locked_until:
                return False, 0.0
            now = datetime.now(timezone.utc)
            if user.locked_until > now:
                remaining = (user.locked_until - now).total_seconds()
                return True, remaining
            return False, 0.0
        finally:
            await session.close()

    @staticmethod
    def _user_to_dict(user: Any) -> dict[str, Any]:
        return {
            "user_id": user.id,
            "email": user.email,
            "role": user.role,
            "is_active": user.is_active,
            "display_name": user.display_name,
            "created_at": str(user.created_at) if user.created_at else "",
            "last_login": str(user.last_login_at) if user.last_login_at else "",
            "password_hash": user.password_hash or "",
            "failed_login_count": getattr(user, "failed_login_count", 0),
            "locked_until": str(user.locked_until) if getattr(user, "locked_until", None) else None,
        }


# ---------------------------------------------------------------------------
# InMemoryAuthBackend — wraps existing AuthManager dicts
# ---------------------------------------------------------------------------


class InMemoryAuthBackend:
    """Auth backend using in-memory dicts (dev/testing only).

    Wraps the same dict-based storage as the current ``AuthManager``
    but exposes it through the ``AuthBackend`` protocol.
    """

    def __init__(self) -> None:
        self._users: dict[str, dict[str, Any]] = {}
        self._email_index: dict[str, str] = {}
        self._api_keys: dict[str, str] = {}
        self._failed_attempts: dict[str, int] = {}
        self._lockouts: dict[str, float] = {}

    async def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        uid = self._email_index.get(email.lower().strip())
        if not uid:
            return None
        return self._users.get(uid)

    async def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        return self._users.get(user_id)

    async def create_user(
        self,
        email: str,
        password_hash: str,
        role: str,
        **extra: Any,
    ) -> dict[str, Any]:
        email_lower = email.lower().strip()
        if email_lower in self._email_index:
            raise ValueError(f"Email '{email_lower}' already registered.")

        uid = extra.get("user_id") or secrets.token_hex(18)
        api_key = f"mak_{secrets.token_hex(24)}"
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()

        user = {
            "user_id": uid,
            "email": email_lower,
            "password_hash": password_hash,
            "role": role,
            "is_active": True,
            "api_key": api_key,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "last_login": "",
            "failed_login_count": 0,
            "locked_until": None,
        }
        self._users[uid] = user
        self._email_index[email_lower] = uid
        self._api_keys[key_hash] = uid
        return user

    async def update_user(self, user_id: str, **fields: Any) -> None:
        user = self._users.get(user_id)
        if user:
            user.update(fields)

    async def get_user_by_api_key(self, key_hash: str) -> dict[str, Any] | None:
        uid = self._api_keys.get(key_hash)
        if not uid:
            return None
        return self._users.get(uid)

    async def record_failed_login(self, user_id: str) -> int:
        self._failed_attempts[user_id] = self._failed_attempts.get(user_id, 0) + 1
        return self._failed_attempts[user_id]

    async def clear_failed_logins(self, user_id: str) -> None:
        self._failed_attempts.pop(user_id, None)
        self._lockouts.pop(user_id, None)

    async def lock_account(self, user_id: str, until_timestamp: float) -> None:
        self._lockouts[user_id] = until_timestamp

    async def is_locked(self, user_id: str) -> tuple[bool, float]:
        lockout_until = self._lockouts.get(user_id, 0)
        if lockout_until > time.time():
            return True, lockout_until - time.time()
        return False, 0.0


# ---------------------------------------------------------------------------
# ChromaVectorStoreAdapter
# ---------------------------------------------------------------------------


class ChromaVectorStoreAdapter:
    """Wraps ChromaDB client to satisfy VectorStoreProvider protocol.

    Supports both PersistentClient (dev) and HttpClient (production).
    Production should set ``CHROMA_MODE=client`` to connect to the
    ChromaDB server container, enabling multi-worker scaling.
    """

    def __init__(self, client: Any) -> None:
        """
        Parameters
        ----------
        client:
            A ``chromadb.PersistentClient`` or ``chromadb.HttpClient``.
        """
        self._client = client

    def add_documents(
        self,
        documents: Sequence[dict[str, Any]],
        collection: str,
    ) -> int:
        coll = self._client.get_or_create_collection(collection)
        ids = [doc.get("id", secrets.token_hex(8)) for doc in documents]
        texts = [doc.get("text", "") for doc in documents]
        metadatas = [doc.get("metadata", {}) for doc in documents]
        coll.add(ids=ids, documents=texts, metadatas=metadatas)
        return len(documents)

    def query(
        self,
        query_text: str,
        collection: str,
        *,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        try:
            coll = self._client.get_collection(collection)
        except Exception:
            return []
        results = coll.query(query_texts=[query_text], n_results=top_k)
        docs = []
        for i, doc_id in enumerate(results.get("ids", [[]])[0]):
            docs.append({
                "id": doc_id,
                "text": results.get("documents", [[]])[0][i] if results.get("documents") else "",
                "metadata": results.get("metadatas", [[]])[0][i] if results.get("metadatas") else {},
                "distance": results.get("distances", [[]])[0][i] if results.get("distances") else None,
            })
        return docs

    def delete_collection(self, collection: str) -> None:
        try:
            self._client.delete_collection(collection)
        except Exception:
            pass

    def list_collections(self) -> list[str]:
        return [c.name for c in self._client.list_collections()]


# ---------------------------------------------------------------------------
# DatabaseHITLQueue — wires HITL queue to HITLReviewRepository
# ---------------------------------------------------------------------------


class DatabaseHITLQueue:
    """HITL queue backed by the SQL database.

    Replaces the in-memory ``list[AgentMessage]`` in HumanInLoopAgent
    with persistent, multi-process-safe database storage.
    """

    def __init__(self, session_factory: Any) -> None:
        self._session_factory = session_factory

    async def enqueue(
        self,
        item: dict[str, Any],
        *,
        priority: int = 0,
    ) -> str:
        from db.repositories import HITLReviewRepository
        session = self._session_factory()
        try:
            repo = HITLReviewRepository(session)
            review = await repo.create(
                conversation_id=item.get("conversation_id", ""),
                trace_id=item.get("trace_id", ""),
                original_query=item.get("query", ""),
                original_response=item.get("response", ""),
                confidence=item.get("confidence", 0.0),
                priority=priority,
            )
            await session.commit()
            return review.id
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    async def get_pending(self, limit: int = 50) -> list[dict[str, Any]]:
        from db.repositories import HITLReviewRepository
        session = self._session_factory()
        try:
            repo = HITLReviewRepository(session)
            reviews = await repo.get_pending(limit=limit)
            return [
                {
                    "review_id": r.id,
                    "conversation_id": r.conversation_id,
                    "trace_id": r.trace_id,
                    "query": r.original_query,
                    "response": r.original_response,
                    "confidence": r.confidence,
                    "status": r.status,
                    "priority": r.priority,
                }
                for r in reviews
            ]
        finally:
            await session.close()

    async def complete(
        self,
        review_id: str,
        status: str,
        *,
        notes: str | None = None,
    ) -> None:
        from db.repositories import HITLReviewRepository
        session = self._session_factory()
        try:
            repo = HITLReviewRepository(session)
            await repo.complete_review(review_id, status, reviewer_notes=notes)
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    async def count_pending(self) -> int:
        from db.repositories import HITLReviewRepository
        session = self._session_factory()
        try:
            repo = HITLReviewRepository(session)
            return await repo.count_pending()
        finally:
            await session.close()


# ---------------------------------------------------------------------------
# InMemoryHITLQueue — wraps existing list-based queue
# ---------------------------------------------------------------------------


class InMemoryHITLQueue:
    """HITL queue using an in-memory list (dev/testing only)."""

    def __init__(self) -> None:
        self._queue: list[dict[str, Any]] = []
        self._counter = 0

    async def enqueue(
        self,
        item: dict[str, Any],
        *,
        priority: int = 0,
    ) -> str:
        self._counter += 1
        review_id = f"review_{self._counter}"
        item["review_id"] = review_id
        item["priority"] = priority
        item["status"] = "pending"
        self._queue.append(item)
        return review_id

    async def get_pending(self, limit: int = 50) -> list[dict[str, Any]]:
        pending = [q for q in self._queue if q.get("status") == "pending"]
        pending.sort(key=lambda x: x.get("priority", 0), reverse=True)
        return pending[:limit]

    async def complete(
        self,
        review_id: str,
        status: str,
        *,
        notes: str | None = None,
    ) -> None:
        for item in self._queue:
            if item.get("review_id") == review_id:
                item["status"] = status
                item["notes"] = notes
                break

    async def count_pending(self) -> int:
        return sum(1 for q in self._queue if q.get("status") == "pending")
