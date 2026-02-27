"""
Episodic Memory – Tier 2.

Stores **cross-session** conversation logs keyed by ``patient_id``.
Backed by a local JSON-lines file (upgradeable to a database backend).

Design notes
~~~~~~~~~~~~~
* Each episode is a list of messages (role + content) plus metadata.
* ``store_conversation`` appends; ``retrieve_history`` reads the last
  *N* episodes.
* A future iteration will wrap the OpenMemory project from ``deps/``
  for richer retrieval.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_EPISODES_DIR = Path(__file__).resolve().parent.parent / "data" / "_episodes"

# Platform-specific file locking
_IS_WINDOWS = os.name == "nt"


def _lock_file(fh) -> None:
    """Acquire an exclusive advisory lock on an open file handle."""
    try:
        if _IS_WINDOWS:
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, IOError):
        # If we can't get the lock, proceed anyway (best-effort)
        pass


def _unlock_file(fh) -> None:
    """Release the advisory lock."""
    try:
        if _IS_WINDOWS:
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_UN)
    except (OSError, IOError):
        pass


class EpisodicMemory:
    """Cross-session patient interaction log.

    Parameters
    ----------
    storage_dir:
        Directory for episode files.  Defaults to
        ``<project>/data/_episodes/``.
    use_open_memory:
        If True, also stores/retrieves episodes via the OpenMemory
        adapter for richer semantic retrieval.
    """

    def __init__(
        self,
        storage_dir: Path | None = None,
        *,
        use_open_memory: bool = True,
    ) -> None:
        self._dir = storage_dir or _EPISODES_DIR
        self._dir.mkdir(parents=True, exist_ok=True)

        # -- OpenMemory enhanced backend ----------------------------------
        self._om: Any = None
        if use_open_memory:
            try:
                from integrations.adapters import OpenMemoryAdapter
                self._om = OpenMemoryAdapter()
                if not self._om.available:
                    self._om = None
            except Exception:
                self._om = None

        logger.info(
            "episodic_memory_init",
            dir=str(self._dir),
            open_memory=self._om is not None,
        )

    # -- Public API -------------------------------------------------------

    def store_conversation(
        self,
        session_id: str,
        patient_id: str,
        messages: list[dict[str, Any]],
    ) -> None:
        """Append a conversation episode for *patient_id*.

        Parameters
        ----------
        session_id:
            Unique session identifier.
        patient_id:
            Patient / entity identifier.
        messages:
            List of ``{"role": "user"|"assistant", "content": "..."}``
            dicts.
        """
        record = {
            "session_id": session_id,
            "patient_id": patient_id,
            "timestamp": time.time(),
            "messages": messages,
        }
        # Sanitize patient_id to prevent path traversal
        safe_id = re.sub(r'[^a-zA-Z0-9_\-]', '_', patient_id)
        path = self._dir / f"{safe_id}.jsonl"
        with open(path, "a", encoding="utf-8") as fh:
            _lock_file(fh)
            try:
                fh.write(json.dumps(record, default=str) + "\n")
            finally:
                _unlock_file(fh)

        # -- Parallel store to OpenMemory for semantic retrieval ----------
        if self._om is not None:
            try:
                content = " ".join(
                    m.get("content", "") for m in messages if m.get("content")
                )
                self._om.add(
                    content=content,
                    metadata={
                        "patient_id": patient_id,
                        "session_id": session_id,
                        "type": "episodic_conversation",
                    },
                )
            except Exception as exc:
                logger.debug("episodic_openmemory_store_error", error=str(exc))

        logger.debug(
            "episodic_store",
            patient_id=patient_id,
            session_id=session_id,
            n_messages=len(messages),
        )

    def retrieve_history(
        self,
        patient_id: str,
        *,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return the most recent *limit* episodes for *patient_id*.

        Returns
        -------
        list[dict]
            Each dict has ``session_id``, ``timestamp``, ``messages``.
        """
        path = self._dir / f"{re.sub(r'[^a-zA-Z0-9_-]', '_', patient_id)}.jsonl"
        if not path.exists():
            # If file missing, try OpenMemory as secondary source
            if self._om is not None:
                try:
                    results = self._om.search(
                        query=f"patient:{patient_id}",
                        limit=limit,
                    )
                    return results[:limit]
                except Exception:
                    pass
            return []

        episodes: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    episodes.append(json.loads(line))
        # Return the most recent *limit*
        return episodes[-limit:]

    # -- Cost optimization: auto-prune old episodes -----------------------

    def prune_old_episodes(self, *, ttl_days: int | None = None) -> int:
        """Remove JSONL entries older than *ttl_days*.

        Reads each file, keeps only entries within TTL, rewrites file.
        Returns total number of pruned entries.

        Defaults to ``EPISODIC_TTL_DAYS`` from config (90 days).
        """
        if ttl_days is None:
            from core.config import EPISODIC_TTL_DAYS
            ttl_days = EPISODIC_TTL_DAYS

        cutoff = time.time() - (ttl_days * 86400)
        total_pruned = 0

        for path in self._dir.glob("*.jsonl"):
            try:
                with open(path, "r+", encoding="utf-8") as fh:
                    _lock_file(fh)
                    try:
                        lines = fh.readlines()

                        kept: list[str] = []
                        for line in lines:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                record = json.loads(line)
                                if record.get("timestamp", 0) >= cutoff:
                                    kept.append(line)
                                else:
                                    total_pruned += 1
                            except json.JSONDecodeError:
                                kept.append(line)  # keep malformed lines

                        # Rewrite in place while holding the lock
                        fh.seek(0)
                        fh.truncate()
                        for k in kept:
                            fh.write(k + "\n")
                    finally:
                        _unlock_file(fh)

                # Remove empty files (outside the lock)
                if not kept:
                    path.unlink(missing_ok=True)

            except Exception as exc:
                logger.warning("episodic_prune_error", path=str(path), error=str(exc))

        if total_pruned:
            logger.info("episodic_prune_done", pruned=total_pruned, ttl_days=ttl_days)
        return total_pruned