"""
Semantic Memory – Tier 3.

Long-term medical knowledge store backed by **ChromaDB** vector indices
built during Step 7 (:class:`data.indexer.MimicIndexer`).

This is a thin query façade: it reuses the existing index and returns
retrieved document chunks with metadata.
"""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level singleton – avoids re-loading embedding model per query
# ---------------------------------------------------------------------------
_SHARED_INSTANCE: "SemanticMemory | None" = None


def get_semantic_memory() -> "SemanticMemory":
    """Return (or create) the module-level ``SemanticMemory`` singleton."""
    global _SHARED_INSTANCE
    if _SHARED_INSTANCE is None:
        _SHARED_INSTANCE = SemanticMemory()
    return _SHARED_INSTANCE


class SemanticMemory:
    """Query interface over the ChromaDB / LlamaIndex vector indices.

    Wraps :meth:`MimicIndexer.get_query_engine` and provides a simple
    ``query()`` method for agents.  Optionally uses SimpleMem hybrid
    retrieval for enhanced multi-view search.
    """

    def __init__(self) -> None:
        self._indexer: Any | None = None
        self._engines: dict[str, Any] = {}

        # -- SimpleMem hybrid retrieval (optional) ------------------------
        self._simplemem: Any = None
        try:
            from integrations.adapters import SimpleMemAdapter
            adapter = SimpleMemAdapter()
            if adapter.available:
                self._simplemem = adapter
        except Exception:
            pass

    # -- Lazy indexer access ----------------------------------------------

    @property
    def indexer(self) -> Any:
        if self._indexer is None:
            from data.indexer import MimicIndexer

            self._indexer = MimicIndexer()
            logger.info("semantic_memory_init")
        return self._indexer

    # -- Public API -------------------------------------------------------

    def query(
        self,
        collection: str,
        query_text: str,
        *,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve the top-*k* matching documents from *collection*.

        Parameters
        ----------
        collection:
            One of the 6 indexed collection names (e.g. ``"mimic_icd"``).
        query_text:
            Natural-language search query.
        top_k:
            Number of results to return.

        Returns
        -------
        list[dict]
            Each dict has ``text``, ``metadata``, and ``score`` keys.
        """
        if collection not in self._engines:
            try:
                engine = self.indexer.get_query_engine(
                    collection,
                    similarity_top_k=top_k,
                    bm25_top_k=top_k,
                )
                self._engines[collection] = engine
            except FileNotFoundError:
                logger.warning(
                    "semantic_query_no_index",
                    collection=collection,
                )
                return []

        retriever = self._engines[collection]

        try:
            nodes = retriever.retrieve(query_text)
        except Exception as exc:
            logger.error(
                "semantic_query_error",
                collection=collection,
                error=str(exc),
            )
            return []

        results: list[dict[str, Any]] = []
        for node in nodes[:top_k]:
            results.append(
                {
                    "text": node.get_text() if hasattr(node, "get_text") else str(node),
                    "metadata": node.metadata if hasattr(node, "metadata") else {},
                    "score": node.score if hasattr(node, "score") else None,
                }
            )

        # -- Augment with SimpleMem hybrid retrieval if available ------
        if self._simplemem is not None and len(results) < top_k:
            try:
                sm_results = self._simplemem.hybrid_retrieve(
                    query_text,
                    top_k=top_k - len(results),
                )
                for sr in sm_results:
                    results.append({
                        "text": sr.get("content", ""),
                        "metadata": {"source": "simplemem", **sr.get("metadata", {})},
                        "score": sr.get("score"),
                    })
            except Exception as exc:
                logger.debug("simplemem_augment_error", error=str(exc))

        logger.debug(
            "semantic_query",
            collection=collection,
            query=query_text[:80],
            results=len(results),
        )
        return results

    def list_collections(self) -> list[str]:
        """Return names of all indexed collections."""
        return self.indexer.list_collections()

    async def aquery(
        self,
        collection: str,
        query_text: str,
        *,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Async wrapper — runs ``query()`` in a thread to avoid blocking."""
        return await asyncio.to_thread(
            self.query, collection, query_text, top_k=top_k
        )
