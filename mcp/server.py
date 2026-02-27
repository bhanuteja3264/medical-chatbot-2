"""
Medical MCP Server.

A lightweight **FastAPI-based** Model Context Protocol server that
exposes the 8 MIMIC-IV-Ext-CEKG tools defined in ``mcp.tools``.

Why FastAPI instead of an external ``medical-mcp`` repo?
- No ``medical-mcp`` Python package exists yet — building our own keeps
  us dependency-free and lets us version-control the tool surface.
- FastAPI gives us async support, automatic OpenAPI docs (``/docs``),
  and a ``/health`` endpoint out of the box.

Agents never touch MIMIC data directly; they POST to this server which
delegates to the tool functions via ``mcp.tools.MIMIC_MCP_TOOLS``.

Start the server
----------------
::

    python -m mcp.server                       # defaults
    python -m mcp.server --host 0.0.0.0 --port 8765

Endpoints
---------
GET  /health                → ``{"status": "ok", "tools": [...]}``
GET  /tools                 → list of registered tool names + descriptions
POST /tools/{tool_name}     → execute a tool with JSON body as kwargs
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any

import structlog
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from mcp.tools import MIMIC_MCP_TOOLS, TOOL_NAMES

logger = structlog.get_logger(__name__)

# -- External adapter (medical-mcp FDA/PubMed tools) -------------------------
_medical_mcp: Any = None
try:
    from integrations.adapters import MedicalMCPAdapter
    _medical_mcp = MedicalMCPAdapter()
    if not _medical_mcp.available:
        _medical_mcp = None
except Exception:
    pass

# --------------------------------------------------------------------------- #
# FastAPI app
# --------------------------------------------------------------------------- #
app = FastAPI(
    title="Medical MCP Server",
    description="Model Context Protocol server exposing MIMIC-IV-Ext-CEKG tools",
    version="0.1.0",
)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class HealthResponse(BaseModel):
    status: str = "ok"
    tools: list[str]


class ToolInfo(BaseModel):
    name: str
    description: str


class ToolCallRequest(BaseModel):
    """Generic tool-call body — holds arbitrary kwargs."""
    kwargs: dict[str, Any] = {}


class ToolCallResponse(BaseModel):
    tool: str
    result: dict[str, Any]
    error: str | None = None


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check — returns list of registered tools."""
    return HealthResponse(tools=TOOL_NAMES)


@app.get("/tools", response_model=list[ToolInfo])
async def list_tools() -> list[ToolInfo]:
    """List every registered MCP tool with its description."""
    return [
        ToolInfo(name=name, description=info["description"])
        for name, info in MIMIC_MCP_TOOLS.items()
    ]


@app.post("/tools/{tool_name}", response_model=ToolCallResponse)
async def call_tool(tool_name: str, body: ToolCallRequest) -> ToolCallResponse:
    """Execute a tool by name.

    The request body should contain a ``kwargs`` dict that will be
    unpacked and passed to the tool function.  The tool's Pydantic input
    model validates the kwargs before execution.
    """
    if tool_name not in MIMIC_MCP_TOOLS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown tool '{tool_name}'. Available: {TOOL_NAMES}",
        )

    meta = MIMIC_MCP_TOOLS[tool_name]
    func = meta["func"]
    input_model = meta["input_model"]

    # Validate inputs via the tool's Pydantic model
    try:
        validated = input_model(**body.kwargs)
    except Exception as exc:
        logger.error("tool_input_validation_error", tool=tool_name, error=str(exc))
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Execute the tool function (blocking because MimicLoader uses pandas I/O).
    # We wrap it in run_in_executor to keep the event loop free.
    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(
            None,
            lambda: func(**validated.model_dump(exclude_none=False)),
        )
    except ValueError as exc:
        logger.error("tool_execution_error", tool=tool_name, error=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("tool_unexpected_error", tool=tool_name)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    logger.info("tool_call_success", tool=tool_name)
    return ToolCallResponse(tool=tool_name, result=result)


# --------------------------------------------------------------------------- #
# Medical-MCP proxy endpoints (FDA / PubMed / WHO)
# --------------------------------------------------------------------------- #
class MedicalMCPSearchRequest(BaseModel):
    query: str
    limit: int = 10


@app.post("/medical-mcp/search-drugs")
async def search_drugs(body: MedicalMCPSearchRequest) -> dict[str, Any]:
    """Search FDA drug database via medical-mcp."""
    if _medical_mcp is None:
        raise HTTPException(503, "medical-mcp adapter not available")
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, lambda: _medical_mcp.search_drugs(body.query, limit=body.limit)
    )


@app.post("/medical-mcp/search-literature")
async def search_literature(body: MedicalMCPSearchRequest) -> dict[str, Any]:
    """Search PubMed literature via medical-mcp."""
    if _medical_mcp is None:
        raise HTTPException(503, "medical-mcp adapter not available")
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, lambda: _medical_mcp.search_literature(body.query, limit=body.limit)
    )


@app.post("/medical-mcp/search-guidelines")
async def search_guidelines(body: MedicalMCPSearchRequest) -> dict[str, Any]:
    """Search WHO guidelines via medical-mcp."""
    if _medical_mcp is None:
        raise HTTPException(503, "medical-mcp adapter not available")
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, lambda: _medical_mcp.search_guidelines(body.query, limit=body.limit)
    )


# --------------------------------------------------------------------------- #
# CLI entry-point
# --------------------------------------------------------------------------- #
def main() -> None:
    """Parse CLI args and start the Uvicorn server."""
    parser = argparse.ArgumentParser(description="Medical MCP Server")
    parser.add_argument("--host", default="localhost", help="Bind host (default: localhost)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--reload", action="store_true", help="Enable hot-reload (dev)")
    args = parser.parse_args()

    logger.info(
        "mcp_server_starting",
        host=args.host,
        port=args.port,
    )
    uvicorn.run(
        "mcp.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
