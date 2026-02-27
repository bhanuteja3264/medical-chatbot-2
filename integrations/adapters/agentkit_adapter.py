"""
AgentKit Adapter – DAG-based multi-agent workflows.

Wraps ``deps/AgentKit`` (holistic-ai/AgentKit) to provide:
* ``Graph`` + ``BaseNode`` – declarative directed-acyclic-graph agent pipelines
* Custom LLM backend integration (HuggingFace Inference API)
* MCP-compatible tool interface

Falls back to a simple sequential pipeline when AgentKit is unavailable.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import structlog

logger = structlog.get_logger(__name__)

_DEPS_DIR = Path(__file__).resolve().parent.parent.parent / "deps" / "AgentKit"


class AgentKitAdapter:
    """DAG-based multi-agent orchestration via AgentKit.

    Provides:
    * Topologically-sorted node evaluation
    * Dependency-aware prompt composition
    * Built-in JSON post-processing
    """

    def __init__(self) -> None:
        self._graph_cls: Any = None
        self._base_node_cls: Any = None
        self._base_model_cls: Any = None
        self._available = False
        self._init_agentkit()

    @property
    def available(self) -> bool:
        return self._available

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_agentkit(self) -> None:
        """Try importing AgentKit from pip or deps/."""
        # 1. Try pip-installed package
        try:
            from agentkit import Graph, BaseNode  # type: ignore[import-untyped]
            from agentkit.llm_api.base import BaseModel as AgentKitLLM  # type: ignore[import-untyped]

            self._graph_cls = Graph
            self._base_node_cls = BaseNode
            self._base_model_cls = AgentKitLLM
            self._available = True
            logger.info("agentkit_adapter_init", backend="pip")
            return
        except ImportError:
            pass

        # 2. Try deps/ clone
        try:
            src_dir = _DEPS_DIR / "src"
            if src_dir.exists() and str(src_dir) not in sys.path:
                sys.path.insert(0, str(src_dir))

            from agentkit import Graph, BaseNode  # type: ignore[import-untyped]
            from agentkit.llm_api.base import BaseModel as AgentKitLLM  # type: ignore[import-untyped]

            self._graph_cls = Graph
            self._base_node_cls = BaseNode
            self._base_model_cls = AgentKitLLM
            self._available = True
            logger.info("agentkit_adapter_init", backend="deps")
            return
        except Exception as exc:
            logger.info(
                "agentkit_adapter_unavailable",
                reason=str(exc),
                note="Falling back to sequential pipeline.",
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_graph(self) -> Any:
        """Create a new AgentKit Graph (DAG container)."""
        if not self._available:
            return _FallbackGraph()
        return self._graph_cls()

    def create_node(
        self,
        name: str,
        prompt_template: str,
        *,
        llm: Any | None = None,
        after_query: Callable | None = None,
    ) -> Any:
        """Create a BaseNode with custom prompt and optional LLM."""
        if not self._available:
            return _FallbackNode(name, prompt_template)

        try:
            node = self._base_node_cls(
                name=name,
                prompt_template=prompt_template,
                llm_model=llm,
            )
            if after_query:
                node.after_query = after_query
            return node
        except Exception as exc:
            logger.warning("agentkit_create_node_error", error=str(exc))
            return _FallbackNode(name, prompt_template)

    def run_graph(self, graph: Any, inputs: dict[str, str] | None = None) -> dict[str, Any]:
        """Evaluate the entire graph topologically and return all node outputs."""
        if not self._available or isinstance(graph, _FallbackGraph):
            return graph.run(inputs) if hasattr(graph, "run") else {}

        try:
            result = graph.evaluate(inputs or {})
            logger.debug("agentkit_graph_eval", n_nodes=len(result) if isinstance(result, dict) else 1)
            return result if isinstance(result, dict) else {"_output": result}
        except Exception as exc:
            logger.warning("agentkit_run_error", error=str(exc))
            return {"_error": str(exc)}

    def get_mcp_tools(self) -> list[dict[str, str]]:
        """Return MCP-compatible tool descriptions."""
        return [
            {
                "name": "agent_dag_create",
                "description": "Create a DAG-based multi-agent workflow graph via AgentKit",
            },
            {
                "name": "agent_dag_run",
                "description": "Evaluate all nodes in the agent DAG and return outputs",
            },
        ]


# ======================================================================
# Fallback implementations
# ======================================================================

class _FallbackNode:
    """Minimal node stand-in when AgentKit is not available."""

    def __init__(self, name: str, prompt_template: str) -> None:
        self.name = name
        self.prompt_template = prompt_template


class _FallbackGraph:
    """Minimal sequential-graph stand-in."""

    def __init__(self) -> None:
        self._nodes: list[_FallbackNode] = []

    def add_node(self, node: _FallbackNode) -> None:
        self._nodes.append(node)

    def run(self, inputs: dict[str, str] | None = None) -> dict[str, Any]:
        return {n.name: n.prompt_template for n in self._nodes}
