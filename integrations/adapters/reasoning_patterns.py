"""
Reasoning Patterns – curated agentic reasoning strategies.

Based on ``deps/Awesome-Agentic-Reasoning`` (JeffreyYou/Awesome-Agentic-Reasoning),
a curated catalog of reasoning strategies from recent AI research.

This module provides a structured catalog of reasoning patterns that can be
applied by the L6 reasoning agent and other system agents for enhanced
clinical decision making.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class ReasoningPattern:
    """A single reasoning strategy."""

    name: str
    category: str
    description: str
    steps: list[str]
    applicable_to: list[str] = field(default_factory=list)
    reference: str = ""


# ======================================================================
# Curated pattern catalog
# ======================================================================

_PATTERNS: list[ReasoningPattern] = [
    ReasoningPattern(
        name="Chain-of-Thought",
        category="sequential",
        description="Decompose complex reasoning into a chain of intermediate steps, "
        "making the reasoning process explicit and verifiable.",
        steps=[
            "Identify the core question",
            "Break into sub-questions",
            "Reason through each sub-question step by step",
            "Synthesise sub-answers into a final answer",
            "Verify consistency of the chain",
        ],
        applicable_to=["diagnosis", "differential_diagnosis", "clinical_reasoning"],
        reference="Wei et al., 2022 – Chain-of-Thought Prompting",
    ),
    ReasoningPattern(
        name="Tree-of-Thought",
        category="branching",
        description="Explore multiple reasoning paths simultaneously, evaluate each "
        "branch, and select the most promising trajectory.",
        steps=[
            "Generate multiple initial hypotheses",
            "Expand each hypothesis into a reasoning branch",
            "Evaluate branches using domain heuristics",
            "Prune unlikely branches",
            "Commit to the strongest branch or synthesise",
        ],
        applicable_to=["differential_diagnosis", "treatment_planning"],
        reference="Yao et al., 2023 – Tree of Thoughts",
    ),
    ReasoningPattern(
        name="Self-Reflection",
        category="metacognitive",
        description="After generating an answer, critically evaluate it for errors, "
        "biases, and gaps, then revise if necessary.",
        steps=[
            "Generate initial reasoning and answer",
            "Review for logical errors or unsupported claims",
            "Check for cognitive biases (anchoring, confirmation)",
            "Identify missing evidence or alternative explanations",
            "Revise answer incorporating reflection feedback",
        ],
        applicable_to=["diagnosis", "clinical_reasoning", "safety_check"],
        reference="Shinn et al., 2023 – Reflexion",
    ),
    ReasoningPattern(
        name="Abductive Reasoning",
        category="inference",
        description="Given observations, infer the most plausible explanation. "
        "Core method for clinical differential diagnosis.",
        steps=[
            "Collect all available observations / symptoms",
            "Generate candidate explanations (diagnoses)",
            "Evaluate each candidate against the evidence",
            "Rank by explanatory power and parsimony",
            "Identify discriminating tests to differentiate top candidates",
        ],
        applicable_to=["diagnosis", "differential_diagnosis"],
        reference="Peirce, 1883 – Abductive logic; applied to medical AI",
    ),
    ReasoningPattern(
        name="Retrieval-Augmented Reasoning",
        category="grounded",
        description="Ground reasoning in external evidence by retrieving relevant "
        "documents, guidelines, or case studies before answering.",
        steps=[
            "Formulate retrieval query from the clinical question",
            "Retrieve relevant medical literature / guidelines",
            "Assess relevance and quality of retrieved evidence",
            "Integrate evidence into reasoning chain",
            "Cite sources for traceability",
        ],
        applicable_to=["evidence_based_medicine", "guideline_compliance", "literature_review"],
        reference="Lewis et al., 2020 – RAG",
    ),
    ReasoningPattern(
        name="Multi-Agent Debate",
        category="collaborative",
        description="Multiple agents with different perspectives debate a question, "
        "challenge each other's reasoning, and converge on a consensus.",
        steps=[
            "Assign distinct roles / perspectives to agents",
            "Each agent generates independent reasoning",
            "Agents critique each other's arguments",
            "Identify points of agreement and disagreement",
            "Synthesise a consensus or highlight unresolved tensions",
        ],
        applicable_to=["complex_diagnosis", "treatment_planning", "ethics"],
        reference="Du et al., 2023 – Improving Factuality through Multi-Agent Debate",
    ),
    ReasoningPattern(
        name="Causal Reasoning",
        category="causal",
        description="Reason about cause-and-effect relationships using structured "
        "causal models to understand disease mechanisms.",
        steps=[
            "Identify potential causal variables",
            "Construct a causal graph (DAG)",
            "Determine intervention vs. observation",
            "Estimate causal effects using available data",
            "Validate against known pathophysiology",
        ],
        applicable_to=["pathophysiology", "drug_interaction", "treatment_effect"],
        reference="Pearl, 2009 – Causality",
    ),
    ReasoningPattern(
        name="Analogical Reasoning",
        category="transfer",
        description="Draw on similar past cases to reason about a new case, "
        "transferring insights while noting key differences.",
        steps=[
            "Identify relevant similar cases from memory",
            "Map structural similarities and differences",
            "Transfer applicable insights to current case",
            "Adjust for contextual differences",
            "Validate transferred conclusions",
        ],
        applicable_to=["rare_disease", "unusual_presentation", "case_comparison"],
        reference="Gentner, 1983 – Structure-Mapping Theory",
    ),
]


class ReasoningPatterns:
    """Catalog of agentic reasoning patterns for clinical AI.

    Curated from Awesome-Agentic-Reasoning research papers,
    adapted for medical/clinical decision support.
    """

    def __init__(self) -> None:
        self._patterns = {p.name: p for p in _PATTERNS}
        logger.info("reasoning_patterns_loaded", count=len(self._patterns))

    @property
    def available(self) -> bool:
        return True

    def list_patterns(self, *, category: str | None = None) -> list[dict[str, Any]]:
        """List all available reasoning patterns.

        Parameters
        ----------
        category:
            Filter by category (sequential, branching, metacognitive, etc.).
        """
        patterns = list(self._patterns.values())
        if category:
            patterns = [p for p in patterns if p.category == category]
        return [
            {
                "name": p.name,
                "category": p.category,
                "description": p.description,
                "applicable_to": p.applicable_to,
            }
            for p in patterns
        ]

    def get_pattern(self, name: str) -> ReasoningPattern | None:
        """Get a specific reasoning pattern by name."""
        return self._patterns.get(name)

    def recommend(self, task: str) -> list[ReasoningPattern]:
        """Recommend reasoning patterns for a clinical task.

        Parameters
        ----------
        task:
            Task type (e.g., "diagnosis", "treatment_planning").

        Returns
        -------
        list[ReasoningPattern]
            Matching patterns sorted by relevance.
        """
        matches = [
            p for p in self._patterns.values()
            if task in p.applicable_to or any(task in a for a in p.applicable_to)
        ]
        if not matches:
            # Return Chain-of-Thought as default for unknown tasks
            cot = self._patterns.get("Chain-of-Thought")
            return [cot] if cot else []
        return matches

    def get_steps(self, name: str) -> list[str]:
        """Get the step-by-step procedure for a reasoning pattern."""
        pattern = self._patterns.get(name)
        return pattern.steps if pattern else []

    def add_custom_pattern(self, pattern: ReasoningPattern) -> None:
        """Add a custom reasoning pattern to the catalog."""
        self._patterns[pattern.name] = pattern
        logger.info("reasoning_pattern_added", name=pattern.name)

    def get_mcp_tools(self) -> list[dict[str, str]]:
        return [
            {
                "name": "list_reasoning_patterns",
                "description": "List available agentic reasoning strategies for clinical AI",
            },
            {
                "name": "recommend_reasoning",
                "description": "Recommend reasoning patterns for a specific clinical task",
            },
        ]
