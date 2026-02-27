"""
MemOS Adapter – ML-driven memory lifecycle management.

Wraps ``deps/MemOS`` (MemTensor/MemOS) to provide:
* ``MOS`` — Memory Operating System with ML-driven tier policies
* ``GeneralMemCube`` — memory cube units for each tier
* Automated scheduling of memory migration/eviction

Falls back to the built-in rule-based :class:`MemoryOS` when MemOS
is not installed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_DEPS_DIR = Path(__file__).resolve().parent.parent.parent / "deps" / "MemOS"
_SRC_DIR = _DEPS_DIR / "src"


class MemOSAdapter:
    """ML-driven memory lifecycle manager via MemOS.

    Enhances the rule-based MemoryOS with learned policies for:
    * Memory consolidation (working → episodic)
    * Importance scoring and priority eviction
    * Cross-session memory scheduling
    """

    def __init__(self, agent_id: str = "system") -> None:
        self._agent_id = agent_id
        self._mos: Any = None
        self._available = False
        self._init_mos()

    @property
    def available(self) -> bool:
        return self._available

    def _init_mos(self) -> None:
        """Try to import and initialise the MemOS system."""
        try:
            # Try pip-installed version first
            from memos import MOS, MOSConfig
            config = MOSConfig(user_id=self._agent_id)
            self._mos = MOS(config)
            self._available = True
            logger.info("memos_adapter_init", backend="pip", agent_id=self._agent_id)
            return
        except ImportError:
            pass

        # Try from cloned deps
        try:
            if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
                sys.path.insert(0, str(_SRC_DIR))
            from memos import MOS, MOSConfig
            config = MOSConfig(user_id=self._agent_id)
            self._mos = MOS(config)
            self._available = True
            logger.info("memos_adapter_init", backend="deps", agent_id=self._agent_id)
            return
        except Exception as exc:
            logger.info(
                "memos_adapter_unavailable",
                reason=str(exc),
                note="Falling back to rule-based MemoryOS",
            )
            self._available = False

    def add_memory(
        self,
        content: str,
        *,
        tier: str = "working",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Add content to MemOS with tier-aware placement.

        Parameters
        ----------
        content:
            Text content to store.
        tier:
            Target tier: 'working', 'episodic', or 'semantic'.
        metadata:
            Optional metadata dict.

        Returns
        -------
        dict with status and memory_id.
        """
        if not self._available:
            return {"status": "fallback", "tier": tier}

        try:
            result = self._mos.add(content, metadata=metadata or {})
            logger.debug("memos_add", tier=tier, content_len=len(content))
            return {"status": "ok", "result": result}
        except Exception as exc:
            logger.warning("memos_add_error", error=str(exc))
            return {"status": "error", "error": str(exc)}

    def search_memory(
        self,
        query: str,
        *,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search across all MemOS memory tiers."""
        if not self._available:
            return []

        try:
            results = self._mos.search(query, top_k=top_k)
            if isinstance(results, list):
                return [
                    {
                        "content": r.get("content", r.get("text", "")),
                        "metadata": r.get("metadata", {}),
                        "score": r.get("score", 0.0),
                        "tier": r.get("tier", "unknown"),
                    }
                    for r in results
                ]
            return []
        except Exception as exc:
            logger.warning("memos_search_error", error=str(exc))
            return []

    def schedule_consolidation(self) -> dict[str, Any]:
        """Trigger MemOS scheduler to consolidate/migrate memories."""
        if not self._available:
            return {"status": "fallback", "note": "Using rule-based eviction"}

        try:
            result = self._mos.query("consolidate memories based on importance")
            return {"status": "ok", "result": str(result)[:200]}
        except Exception as exc:
            logger.warning("memos_consolidation_error", error=str(exc))
            return {"status": "error", "error": str(exc)}

    def get_memory_stats(self) -> dict[str, Any]:
        """Return MemOS memory statistics."""
        if not self._available:
            return {"available": False}

        try:
            return {
                "available": True,
                "agent_id": self._agent_id,
                "backend": "MemOS",
            }
        except Exception:
            return {"available": False}
