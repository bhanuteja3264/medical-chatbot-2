"""
SimpleMem Adapter – semantic memory compression & hybrid retrieval.

Wraps ``deps/SimpleMem`` (aiming-lab/SimpleMem) to provide:
* ``MemoryBuilder`` – semantic structured compression of dialogues
* ``HybridRetriever`` – intent-aware multi-view retrieval
* MCP-compatible tool interface

Falls back to basic vector search when SimpleMem deps are unavailable.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_DEPS_DIR = Path(__file__).resolve().parent.parent.parent / "deps" / "SimpleMem"


class SimpleMemAdapter:
    """Semantic memory compression and hybrid retrieval via SimpleMem.

    Enhances memory with:
    * Sliding-window dialogue segmentation
    * Semantic structured compression
    * Intent-aware multi-view retrieval (semantic + lexical + symbolic)
    """

    def __init__(self) -> None:
        self._builder: Any = None
        self._retriever: Any = None
        self._available = False
        self._init_simplemem()

    @property
    def available(self) -> bool:
        return self._available

    def _init_simplemem(self) -> None:
        """Try to import SimpleMem components from cloned deps."""
        try:
            if _DEPS_DIR.exists() and str(_DEPS_DIR) not in sys.path:
                sys.path.insert(0, str(_DEPS_DIR))

            from core.memory_builder import MemoryBuilder
            from core.hybrid_retriever import HybridRetriever

            self._builder = MemoryBuilder
            self._retriever = HybridRetriever
            self._available = True
            logger.info("simplemem_adapter_init", backend="deps")
        except Exception as exc:
            logger.info(
                "simplemem_adapter_unavailable",
                reason=str(exc),
                note="Falling back to basic memory. Install SimpleMem dependencies.",
            )
            self._available = False

    def compress_dialogue(
        self,
        messages: list[dict[str, str]],
        *,
        window_size: int = 5,
    ) -> list[dict[str, Any]]:
        """Compress a dialogue into semantic memory segments.

        Parameters
        ----------
        messages:
            List of ``{"role": "user"|"assistant", "content": "..."}`` dicts.
        window_size:
            Sliding window size for segmentation.

        Returns
        -------
        list[dict]
            Compressed memory segments with ``summary``, ``key_facts``,
            ``entities``.
        """
        if not self._available:
            # Fallback: return raw messages as-is
            return [{"summary": m.get("content", ""), "raw": True} for m in messages[-window_size:]]

        try:
            builder = self._builder()
            segments = builder.build(messages, window_size=window_size)
            logger.debug("simplemem_compress", n_messages=len(messages), n_segments=len(segments))
            return segments if isinstance(segments, list) else [{"summary": str(segments)}]
        except Exception as exc:
            logger.warning("simplemem_compress_error", error=str(exc))
            return [{"summary": m.get("content", ""), "raw": True} for m in messages[-window_size:]]

    def hybrid_retrieve(
        self,
        query: str,
        *,
        memories: list[dict[str, Any]] | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Intent-aware hybrid retrieval over stored memories.

        Combines semantic, lexical, and symbolic search views.

        Parameters
        ----------
        query:
            Search query.
        memories:
            Memory corpus to search over. If None, uses internal store.
        top_k:
            Max results.

        Returns
        -------
        list[dict]
            Ranked results with ``content``, ``score``, ``method``.
        """
        if not self._available:
            return []

        try:
            retriever = self._retriever()
            results = retriever.retrieve(query, memories=memories, top_k=top_k)
            logger.debug("simplemem_retrieve", query=query[:60], results=len(results) if results else 0)
            return results if isinstance(results, list) else []
        except Exception as exc:
            logger.warning("simplemem_retrieve_error", error=str(exc))
            return []

    def get_mcp_tools(self) -> list[dict[str, str]]:
        """Return MCP-compatible tool descriptions for SimpleMem."""
        return [
            {
                "name": "memory_compress",
                "description": "Compress dialogue history into semantic memory segments using SimpleMem",
            },
            {
                "name": "memory_hybrid_search",
                "description": "Intent-aware hybrid retrieval (semantic + lexical + symbolic) via SimpleMem",
            },
        ]
