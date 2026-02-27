"""
Medical-MCP Adapter – FDA / PubMed / WHO tool proxy.

The ``deps/medical-mcp`` repo is a **TypeScript/Node.js** MCP server
that exposes tools: search-drugs, get-drug-details, search-medical-literature,
get-health-statistics, search-clinical-guidelines, search-google-scholar, etc.

This adapter manages the Node.js subprocess and provides a Python-async
interface that mirrors our existing :class:`MCPClient` API.

Falls back to a no-op stub when Node.js / npm is not available.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_DEPS_DIR = Path(__file__).resolve().parent.parent.parent / "deps" / "medical-mcp"


class MedicalMCPAdapter:
    """Proxy for the medical-mcp Node.js MCP server.

    Provides FDA drug search, PubMed literature, WHO statistics,
    and clinical guidelines via the TypeScript MCP server.
    """

    # Tools exposed by medical-mcp
    TOOLS = [
        "search-drugs",
        "get-drug-details",
        "search-drug-nomenclature",
        "get-health-statistics",
        "search-medical-literature",
        "get-article-details",
        "search-google-scholar",
        "search-clinical-guidelines",
        "search-pediatric-guidelines",
    ]

    def __init__(self) -> None:
        self._available = self._check_availability()
        self._process: subprocess.Popen | None = None
        logger.info(
            "medical_mcp_adapter_init",
            available=self._available,
            path=str(_DEPS_DIR),
        )

    @property
    def available(self) -> bool:
        return self._available

    def _check_availability(self) -> bool:
        """Check if Node.js and the medical-mcp repo are usable."""
        if not _DEPS_DIR.exists():
            return False
        if not (_DEPS_DIR / "package.json").exists():
            return False
        # Check node/npx availability
        npx = shutil.which("npx")
        return npx is not None

    async def search_drugs(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        """Search FDA drug database."""
        if not self._available:
            return self._stub_result("search-drugs", query)
        return await self._call_tool("search-drugs", {"query": query, "limit": limit})

    async def get_drug_details(self, drug_id: str) -> dict[str, Any]:
        """Get detailed drug information from FDA."""
        if not self._available:
            return {"error": "medical-mcp not available", "drug_id": drug_id}
        return await self._call_tool("get-drug-details", {"drugId": drug_id})

    async def search_literature(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        """Search PubMed for medical literature."""
        if not self._available:
            return self._stub_result("search-medical-literature", query)
        return await self._call_tool("search-medical-literature", {"query": query, "limit": limit})

    async def get_health_statistics(self, indicator: str, country: str = "USA") -> dict[str, Any]:
        """Get WHO health statistics."""
        if not self._available:
            return {"error": "medical-mcp not available", "indicator": indicator}
        return await self._call_tool("get-health-statistics", {"indicator": indicator, "country": country})

    async def search_guidelines(self, query: str) -> list[dict[str, Any]]:
        """Search clinical guidelines."""
        if not self._available:
            return self._stub_result("search-clinical-guidelines", query)
        return await self._call_tool("search-clinical-guidelines", {"query": query})

    async def _call_tool(self, tool_name: str, args: dict[str, Any]) -> Any:
        """Execute a tool via the MCP protocol (JSON-RPC over stdio)."""
        try:
            request = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": args,
                },
            }

            proc = await asyncio.create_subprocess_exec(
                "npx", "-y", "medical-mcp",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(_DEPS_DIR),
            )

            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=json.dumps(request).encode()),
                timeout=30.0,
            )

            if proc.returncode != 0:
                logger.warning("medical_mcp_error", stderr=stderr.decode()[:200])
                return {"error": f"medical-mcp exited with code {proc.returncode}"}

            # Parse JSON-RPC response
            for line in stdout.decode().strip().split("\n"):
                line = line.strip()
                if line.startswith("{"):
                    try:
                        resp = json.loads(line)
                        if "result" in resp:
                            return resp["result"]
                        if "error" in resp:
                            return {"error": resp["error"]}
                    except json.JSONDecodeError:
                        continue

            return {"raw_output": stdout.decode()[:500]}

        except asyncio.TimeoutError:
            logger.warning("medical_mcp_timeout", tool=tool_name)
            return {"error": "medical-mcp call timed out"}
        except Exception as exc:
            logger.warning("medical_mcp_call_error", tool=tool_name, error=str(exc))
            return {"error": str(exc)}

    @staticmethod
    def _stub_result(tool_name: str, query: str) -> list[dict[str, Any]]:
        """Return a placeholder result when medical-mcp is unavailable."""
        return [{
            "source": "medical-mcp-stub",
            "tool": tool_name,
            "query": query,
            "note": "medical-mcp (Node.js) is not available. Install Node.js and run 'npm install' in deps/medical-mcp.",
        }]

    def get_tool_descriptions(self) -> list[dict[str, str]]:
        """Return tool name + description pairs for MCP server registration."""
        return [
            {"name": "fda_drug_search", "description": "Search FDA drug database via medical-mcp"},
            {"name": "fda_drug_details", "description": "Get FDA drug details via medical-mcp"},
            {"name": "pubmed_search", "description": "Search PubMed literature via medical-mcp"},
            {"name": "who_health_stats", "description": "Get WHO health statistics via medical-mcp"},
            {"name": "clinical_guidelines", "description": "Search clinical guidelines via medical-mcp"},
        ]
