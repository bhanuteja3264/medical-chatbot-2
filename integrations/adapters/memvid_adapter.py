"""
Memvid Adapter – Rust-based single-file AI memory engine.

Wraps ``deps/memvid`` (wizzardx/memvid) via CLI subprocess to provide:
* ``.mv2`` capsule-based crash-safe memory storage
* Vector + lexical + graph hybrid search
* PDF/DOCX document ingestion
* QA over memory (ask interface)

Since memvid is pure Rust with no Python bindings, this adapter uses
``cargo run`` or a compiled binary via subprocess with JSON I/O.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_DEPS_DIR = Path(__file__).resolve().parent.parent.parent / "deps" / "memvid"


class MemvidAdapter:
    """Crash-safe memory via the memvid Rust engine.

    Provides:
    * Document ingestion (PDF, DOCX, text)
    * Vector + lexical + graph hybrid search
    * Natural-language QA over memory capsules
    * Memory card extraction
    """

    def __init__(self, *, capsule_dir: str | Path | None = None) -> None:
        self._capsule_dir = Path(capsule_dir) if capsule_dir else _DEPS_DIR / "capsules"
        self._binary: Path | None = None
        self._available = False
        self._init_memvid()

    @property
    def available(self) -> bool:
        return self._available

    def _init_memvid(self) -> None:
        """Detect compiled memvid binary or cargo availability."""
        # Check for pre-built binary
        for candidate in [
            _DEPS_DIR / "target" / "release" / "memvid.exe",
            _DEPS_DIR / "target" / "release" / "memvid",
            _DEPS_DIR / "target" / "debug" / "memvid.exe",
            _DEPS_DIR / "target" / "debug" / "memvid",
        ]:
            if candidate.exists():
                self._binary = candidate
                self._available = True
                logger.info("memvid_adapter_init", backend="binary", path=str(candidate))
                return

        # Check if cargo is installed for on-demand builds
        try:
            result = subprocess.run(
                ["cargo", "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0 and (_DEPS_DIR / "Cargo.toml").exists():
                self._available = True
                logger.info("memvid_adapter_init", backend="cargo")
                return
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        logger.info(
            "memvid_adapter_unavailable",
            note="Install Rust toolchain or build memvid manually. "
            "Run: cd deps/memvid && cargo build --release",
        )

    def _run_cmd(self, args: list[str], *, timeout: int = 60) -> dict[str, Any]:
        """Execute a memvid CLI command and parse JSON output."""
        if self._binary:
            cmd = [str(self._binary)] + args
        else:
            cmd = ["cargo", "run", "--release", "--"] + args

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(_DEPS_DIR),
            )
            if result.returncode != 0:
                logger.warning("memvid_cmd_error", args=args, stderr=result.stderr[:500])
                return {"error": result.stderr[:500]}

            # Try to parse JSON from stdout
            try:
                return json.loads(result.stdout)
            except json.JSONDecodeError:
                return {"output": result.stdout.strip()}

        except subprocess.TimeoutExpired:
            return {"error": "Command timed out"}
        except FileNotFoundError:
            return {"error": "memvid binary not found"}

    def ingest(self, file_path: str | Path) -> dict[str, Any]:
        """Ingest a document (PDF, DOCX, TXT) into a memory capsule.

        Returns status dict with capsule info.
        """
        if not self._available:
            return {"error": "memvid not available", "status": "unavailable"}

        path = Path(file_path)
        if not path.exists():
            return {"error": f"File not found: {path}"}

        return self._run_cmd(["ingest", str(path.resolve())])

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        capsule: str | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid search across memory capsules.

        Combines vector, lexical, and graph search.
        """
        if not self._available:
            return []

        args = ["search", query, "--top-k", str(top_k)]
        if capsule:
            args += ["--capsule", capsule]

        result = self._run_cmd(args)
        if "error" in result:
            logger.warning("memvid_search_error", error=result["error"])
            return []

        hits = result.get("hits", result.get("results", []))
        return hits if isinstance(hits, list) else []

    def ask(self, question: str, *, capsule: str | None = None) -> str:
        """QA over memory: ask a natural language question."""
        if not self._available:
            return ""

        args = ["ask", question]
        if capsule:
            args += ["--capsule", capsule]

        result = self._run_cmd(args, timeout=120)
        return result.get("answer", result.get("output", ""))

    def get_mcp_tools(self) -> list[dict[str, str]]:
        """Return MCP-compatible tool descriptions."""
        return [
            {
                "name": "memvid_ingest",
                "description": "Ingest a document into a crash-safe .mv2 memory capsule via memvid",
            },
            {
                "name": "memvid_search",
                "description": "Hybrid vector + lexical + graph search over memvid capsules",
            },
            {
                "name": "memvid_ask",
                "description": "Ask a natural language question over memvid memory capsules",
            },
        ]
