"""
OpenMemory Adapter – enhanced episodic memory via CaviraOSS/OpenMemory.

Wraps the ``openmemory`` Python SDK to provide:
* ``add()`` – store a memory with metadata
* ``search()`` – semantic search over stored memories
* ``get_history()`` – retrieve memory history

Falls back to the built-in JSONL :class:`EpisodicMemory` when the
SDK is not installed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_DEPS_DIR = Path(__file__).resolve().parent.parent.parent / "deps" / "OpenMemory"
_SDK_DIR = _DEPS_DIR / "packages" / "openmemory-py" / "src"


class OpenMemoryAdapter:
    """Enhanced episodic memory backed by OpenMemory SDK.

    Provides semantic search, hierarchical memory graphs, and
    cross-session persistence beyond simple JSONL logging.
    """

    def __init__(self, user_id: str = "medical_ai", base_url: str | None = None) -> None:
        self._user_id = user_id
        self._client: Any = None
        self._available = False
        self._init_client(base_url)

    @property
    def available(self) -> bool:
        return self._available

    def _init_client(self, base_url: str | None) -> None:
        """Try to import and initialise the OpenMemory client."""
        try:
            # Try pip-installed version first
            from openmemory import Memory
            self._client = Memory(user_id=self._user_id)
            self._available = True
            logger.info("open_memory_adapter_init", backend="pip", user_id=self._user_id)
            return
        except ImportError:
            pass

        # Try from cloned deps
        try:
            if _SDK_DIR.exists() and str(_SDK_DIR) not in sys.path:
                sys.path.insert(0, str(_SDK_DIR))
            from openmemory import Memory
            self._client = Memory(user_id=self._user_id)
            self._available = True
            logger.info("open_memory_adapter_init", backend="deps", user_id=self._user_id)
            return
        except Exception as exc:
            logger.info(
                "open_memory_adapter_unavailable",
                reason=str(exc),
                note="Falling back to built-in EpisodicMemory",
            )
            self._available = False

    def add(
        self,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
        session_id: str = "",
        patient_id: str = "",
    ) -> dict[str, Any]:
        """Store a memory entry.

        Parameters
        ----------
        content:
            The text content to memorise.
        metadata:
            Optional metadata dict (tags, source, etc.).
        session_id:
            Session identifier for grouping.
        patient_id:
            Patient identifier for filtering.

        Returns
        -------
        dict
            Result with ``memory_id`` and ``status``.
        """
        if not self._available:
            return {"status": "fallback", "note": "OpenMemory not available"}

        try:
            meta = metadata or {}
            meta.update({"session_id": session_id, "patient_id": patient_id})
            result = self._client.add(content, metadata=meta)
            logger.debug("open_memory_add", content_len=len(content))
            return {"status": "ok", "result": result}
        except Exception as exc:
            logger.warning("open_memory_add_error", error=str(exc))
            return {"status": "error", "error": str(exc)}

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        patient_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Semantic search over stored memories.

        Parameters
        ----------
        query:
            Natural-language search query.
        top_k:
            Max results to return.
        patient_id:
            Optional filter by patient.

        Returns
        -------
        list[dict]
            Matching memories with ``content``, ``metadata``, ``score``.
        """
        if not self._available:
            return []

        try:
            filters = {}
            if patient_id:
                filters["patient_id"] = patient_id

            results = self._client.search(query, top_k=top_k, filters=filters if filters else None)
            logger.debug("open_memory_search", query=query[:60], results=len(results) if results else 0)

            if isinstance(results, list):
                return [
                    {
                        "content": r.get("memory", r.get("content", "")),
                        "metadata": r.get("metadata", {}),
                        "score": r.get("score", r.get("similarity", 0.0)),
                    }
                    for r in results
                ]
            return []
        except Exception as exc:
            logger.warning("open_memory_search_error", error=str(exc))
            return []

    def get_history(self, *, patient_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve memory history."""
        if not self._available:
            return []

        try:
            results = self._client.history(limit=limit)
            if patient_id and isinstance(results, list):
                results = [
                    r for r in results
                    if r.get("metadata", {}).get("patient_id") == patient_id
                ]
            return results if isinstance(results, list) else []
        except Exception as exc:
            logger.warning("open_memory_history_error", error=str(exc))
            return []

    def delete(self, memory_id: str) -> bool:
        """Delete a specific memory by ID."""
        if not self._available:
            return False
        try:
            self._client.delete(memory_id)
            return True
        except Exception:
            return False
