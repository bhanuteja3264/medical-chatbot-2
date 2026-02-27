"""
MCP Client for Agents.

Provides ``MCPClient`` — the async HTTP client that agents use to invoke
MIMIC tools exposed by the MCP server (``mcp.server``).

Key features
------------
* **Async-first** — uses ``httpx.AsyncClient`` for non-blocking HTTP.
* **LangChain integration** — ``as_langchain_tools()`` wraps every MCP
  tool as a ``langchain.tools.Tool`` so agents can use them natively.
* **Retry & timeout** — configurable request timeout with structured
  error logging.
* **Sync fallback** — ``call_tool_sync()`` for quick scripts / tests.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import structlog
from langchain_core.tools import Tool

from mcp.tools import MIMIC_MCP_TOOLS, TOOL_NAMES

logger = structlog.get_logger(__name__)

# Default MCP server address (matches mcp/server.py defaults).
_DEFAULT_HOST = "localhost"
_DEFAULT_PORT = 8765
_DEFAULT_TIMEOUT = 120.0  # seconds — some tools scan large tables


class MCPClient:
    """Async HTTP client for the Medical MCP Server.

    Usage
    -----
    >>> client = MCPClient()
    >>> result = asyncio.run(client.call_tool("patient_timeline", entity1_id=12345))
    >>> print(result)

    LangChain integration::

        tools = client.as_langchain_tools()
        # pass `tools` to any LangChain agent
    """

    def __init__(
        self,
        host: str = _DEFAULT_HOST,
        port: int = _DEFAULT_PORT,
        timeout: float = _DEFAULT_TIMEOUT,
    ) -> None:
        self.base_url = f"http://{host}:{port}"
        self.timeout = timeout
        logger.info("mcp_client_init", base_url=self.base_url)

    # ------------------------------------------------------------------ #
    # Async tool call
    # ------------------------------------------------------------------ #
    async def call_tool(self, tool_name: str, **kwargs: Any) -> dict[str, Any]:
        """Call an MCP tool asynchronously.

        Parameters
        ----------
        tool_name:
            One of the registered tool names (see ``TOOL_NAMES``).
        **kwargs:
            Keyword arguments forwarded to the tool function on the
            server side.

        Returns
        -------
        dict
            The ``result`` field from the server's ``ToolCallResponse``.

        Raises
        ------
        httpx.HTTPStatusError
            On 4xx / 5xx responses.
        httpx.ConnectError
            If the MCP server is unreachable.
        """
        url = f"{self.base_url}/tools/{tool_name}"
        payload = {"kwargs": kwargs}
        logger.info("mcp_call_start", tool=tool_name, kwargs=kwargs)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()

        body = response.json()
        logger.info(
            "mcp_call_done",
            tool=tool_name,
            status=response.status_code,
        )
        return body.get("result", body)

    # ------------------------------------------------------------------ #
    # Sync convenience wrapper
    # ------------------------------------------------------------------ #
    def call_tool_sync(self, tool_name: str, **kwargs: Any) -> dict[str, Any]:
        """Synchronous version of :meth:`call_tool` (for scripts / tests).

        Safe to call from both sync and async contexts.  If an event
        loop is already running (e.g., inside FastAPI), the async call
        is dispatched to a background thread to avoid
        ``RuntimeError: asyncio.run() cannot be called from a running event loop``.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # We are inside an async context — run in a new thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, self.call_tool(tool_name, **kwargs))
                return future.result(timeout=self.timeout)
        else:
            return asyncio.run(self.call_tool(tool_name, **kwargs))

    # ------------------------------------------------------------------ #
    # Health check
    # ------------------------------------------------------------------ #
    async def health(self) -> dict[str, Any]:
        """Ping the MCP server's ``/health`` endpoint."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{self.base_url}/health")
            resp.raise_for_status()
            return resp.json()

    # ------------------------------------------------------------------ #
    # LangChain integration
    # ------------------------------------------------------------------ #
    def as_langchain_tools(self) -> list[Tool]:
        """Wrap every MIMIC MCP tool as a LangChain ``Tool``.

        Each tool accepts a **JSON string** as input (standard
        LangChain convention for structured tools) and returns the
        server result as a JSON string.

        Returns
        -------
        list[Tool]
            Ready-to-use LangChain tools for agent construction.
        """
        tools: list[Tool] = []

        for name, meta in MIMIC_MCP_TOOLS.items():

            def _make_func(tool_name: str):  # noqa: ANN202 — closure factory
                """Create a closure over *tool_name* so lambda captures the right value."""

                def _run(input_str: str) -> str:
                    """Parse JSON input, call MCP server, return JSON output."""
                    try:
                        kwargs = json.loads(input_str) if input_str.strip() else {}
                    except json.JSONDecodeError:
                        # If the agent sends plain text, try to interpret it
                        kwargs = {"query": input_str}

                    try:
                        result = self.call_tool_sync(tool_name, **kwargs)
                        return json.dumps(result, default=str)
                    except httpx.ConnectError:
                        return json.dumps({
                            "error": (
                                f"MCP server not reachable at {self.base_url}. "
                                "Start it with: python -m mcp.server"
                            )
                        })
                    except httpx.HTTPStatusError as exc:
                        return json.dumps({
                            "error": f"HTTP {exc.response.status_code}: {exc.response.text}"
                        })

                return _run

            tools.append(
                Tool(
                    name=name,
                    func=_make_func(name),
                    description=meta["description"],
                )
            )

        logger.info("langchain_tools_created", count=len(tools))
        return tools

    # ------------------------------------------------------------------ #
    # Direct (server-less) tools for offline / testing use
    # ------------------------------------------------------------------ #
    @staticmethod
    def as_direct_tools() -> list[Tool]:
        """Create LangChain tools that call tool functions **directly**
        (without going through the HTTP server).

        Useful for testing or single-process deployments where spinning
        up a separate MCP server is unnecessary.
        """
        tools: list[Tool] = []

        for name, meta in MIMIC_MCP_TOOLS.items():
            func = meta["func"]

            def _make_direct(fn, tool_name: str):  # noqa: ANN202
                def _run(input_str: str) -> str:
                    try:
                        kwargs = json.loads(input_str) if input_str.strip() else {}
                    except json.JSONDecodeError:
                        kwargs = {"query": input_str}
                    try:
                        result = fn(**kwargs)
                        return json.dumps(result, default=str)
                    except Exception as exc:
                        return json.dumps({"error": str(exc)})

                return _run

            tools.append(
                Tool(
                    name=name,
                    func=_make_direct(func, name),
                    description=meta["description"],
                )
            )

        logger.info("direct_langchain_tools_created", count=len(tools))
        return tools
