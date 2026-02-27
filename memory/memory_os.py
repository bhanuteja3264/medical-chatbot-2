"""
MemoryOS – Tier 4 / Lifecycle Manager.

Coordinates data movement between the three active memory tiers:

1. **Working** (Redis / in-process dict) – hot, per-session
2. **Episodic** (JSONL files) – warm, cross-session
3. **Semantic** (ChromaDB vectors) – cold, long-term knowledge

Primary responsibilities:

* ``page_to_tier`` – promote or demote data between tiers.
* ``evict_cold_data`` – garbage-collect stale entries from a tier.
* Provide a unified query interface (future).

.. note::

   This is a **rule-based** implementation.  A future version will
   integrate the MemOS project from ``deps/MemOS`` for ML-driven
   lifecycle policies.
"""

from __future__ import annotations

import time
from typing import Any, Literal

import structlog

from memory.working_memory import WorkingMemory
from memory.episodic_memory import EpisodicMemory
from memory.semantic_memory import SemanticMemory

logger = structlog.get_logger(__name__)

Tier = Literal["working", "episodic", "semantic"]


class MemoryOS:
    """Unified memory lifecycle manager.

    Optionally integrates MemOS (ML-driven lifecycle) from ``deps/MemOS``.

    Parameters
    ----------
    agent_id:
        Used to namespace the working-memory instance.
    """

    def __init__(self, agent_id: str = "system") -> None:
        self.working = WorkingMemory(agent_id)
        self.episodic = EpisodicMemory()
        self.semantic = SemanticMemory()

        # -- MemOS ML-driven lifecycle (optional) -------------------------
        self._memos: Any = None
        try:
            from integrations.adapters import MemOSAdapter
            adapter = MemOSAdapter()
            if adapter.available:
                self._memos = adapter
        except Exception:
            pass

        logger.info(
            "memory_os_init",
            agent_id=agent_id,
            memos_available=self._memos is not None,
        )

    # -- Inter-tier data movement -----------------------------------------

    def page_to_tier(
        self,
        data: dict[str, Any],
        *,
        from_tier: Tier,
        to_tier: Tier,
    ) -> None:
        """Move *data* from one tier to another.

        Currently supports:

        * **working → episodic**: flush a session conversation to disk.
        * **episodic → semantic**: (placeholder) would re-index episodes
          into ChromaDB.

        Parameters
        ----------
        data:
            Payload containing at least ``session_id``, ``patient_id``,
            and ``messages`` for working→episodic.
        from_tier:
            Source tier name.
        to_tier:
            Destination tier name.
        """
        logger.info(
            "page_to_tier",
            from_tier=from_tier,
            to_tier=to_tier,
            keys=list(data.keys()),
        )

        if from_tier == "working" and to_tier == "episodic":
            session_id = data.get("session_id", "unknown")
            patient_id = data.get("patient_id", "unknown")
            messages = data.get("messages", [])
            self.episodic.store_conversation(session_id, patient_id, messages)
            # Optionally clear from working memory
            self.working.delete(f"session:{session_id}")
            return

        if from_tier == "episodic" and to_tier == "semantic":
            # Use MemOS for ML-driven consolidation if available
            if self._memos is not None:
                try:
                    self._memos.schedule_consolidation(
                        source_tier="episodic",
                        target_tier="semantic",
                        metadata=data,
                    )
                    logger.info("page_to_tier_memos", note="episodic→semantic via MemOS")
                    return
                except Exception as exc:
                    logger.warning("page_to_tier_memos_error", error=str(exc))

            logger.info(
                "page_to_tier_placeholder",
                note="episodic→semantic not yet implemented",
            )
            return

        logger.warning(
            "page_to_tier_unsupported",
            from_tier=from_tier,
            to_tier=to_tier,
        )

    # -- Eviction ---------------------------------------------------------

    def evict_cold_data(
        self,
        tier: Tier,
        *,
        threshold_seconds: float = 3600,
    ) -> int:
        """Remove stale entries from *tier* older than *threshold_seconds*.

        Returns
        -------
        int
            Number of entries evicted.
        """
        evicted = 0

        if tier == "working":
            # Redis TTL handles this automatically.
            # For fallback dict, we don't track timestamps — skip.
            logger.debug("evict_working_noop")
            return 0

        if tier == "episodic":
            # Walk episode files and remove old records.
            import json

            cutoff = time.time() - threshold_seconds
            for path in self.episodic._dir.glob("*.jsonl"):
                kept: list[str] = []
                with open(path, "r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        record = json.loads(line)
                        if record.get("timestamp", 0) >= cutoff:
                            kept.append(line)
                        else:
                            evicted += 1
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(kept) + "\n" if kept else "")

            logger.info("evict_episodic", evicted=evicted)
            return evicted

        logger.warning("evict_unsupported_tier", tier=tier)
        return 0
