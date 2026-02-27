"""
L5 – Decision Maker Agent.

Selects the appropriate **information depth** for the response based on
the query's clinical intent, complexity, and available evidence.

Depth levels:

* ``brief``   – 1-2 sentence answer, suitable for simple factual queries.
* ``standard`` – paragraph-level answer with citations.
* ``detailed`` – multi-paragraph deep-dive with differential diagnosis,
  evidence tables, and full MIMIC citations.

The agent also decides whether to request additional specialist input
by setting ``payload.request_specialists = True``.
"""

from __future__ import annotations

import re
from typing import Any

import structlog

from agents.base_agent import BaseAgent, AgentMessage

logger = structlog.get_logger(__name__)

# Heuristic complexity signals
_COMPLEX_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"differential\s+diagnosis", re.I),
    re.compile(r"compare\b.*\bversus\b", re.I),
    re.compile(r"step[- ]?by[- ]?step", re.I),
    re.compile(r"algorithm|protocol|guideline", re.I),
    re.compile(r"multi[- ]?organ|concurrent|comorbid", re.I),
    re.compile(r"prognosis|survival|mortality", re.I),
]

_SIMPLE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^what is\b", re.I),
    re.compile(r"^define\b", re.I),
    re.compile(r"^is\b.*\?$", re.I),
    re.compile(r"normal\s+range", re.I),
]


class DecisionMakerAgent(BaseAgent):
    """L5: Selects response depth and decides on additional retrieval."""

    def __init__(self) -> None:
        super().__init__("L5_DecisionMaker")

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Analyse the query and annotate depth/retrieval decisions.

        Adds to ``payload``:
        * ``info_depth`` – ``"brief"`` | ``"standard"`` | ``"detailed"``
        * ``complexity_score`` – float 0-1
        * ``request_specialists`` – bool
        """
        query = message.payload.get("query", "")
        response = message.payload.get("response", "")

        complexity = self._score_complexity(query)
        depth = self._select_depth(complexity)
        needs_specialists = complexity > 0.5

        message.payload["info_depth"] = depth
        message.payload["complexity_score"] = round(complexity, 3)
        message.payload["request_specialists"] = needs_specialists

        self.log.info(
            "decision_maker",
            depth=depth,
            complexity=round(complexity, 3),
            needs_specialists=needs_specialists,
        )

        # If detailed depth and response is too short, flag for expansion
        if depth == "detailed" and len(response) < 200:
            message.payload["needs_expansion"] = True

        return message

    # -- Scoring helpers --------------------------------------------------

    def _score_complexity(self, query: str) -> float:
        """Return a 0-1 complexity score for *query*."""
        score = 0.0

        # Token count heuristic
        tokens = query.split()
        if len(tokens) > 30:
            score += 0.2
        elif len(tokens) > 15:
            score += 0.1

        # Complex pattern hits
        for pat in _COMPLEX_PATTERNS:
            if pat.search(query):
                score += 0.15

        # Simple pattern hits (reduce complexity)
        for pat in _SIMPLE_PATTERNS:
            if pat.search(query):
                score -= 0.2

        # Number of question marks (multi-part question)
        q_count = query.count("?")
        if q_count > 1:
            score += 0.1 * min(q_count, 3)

        return max(0.0, min(1.0, score))

    @staticmethod
    def _select_depth(complexity: float) -> str:
        """Map complexity score to depth level."""
        if complexity >= 0.6:
            return "detailed"
        if complexity >= 0.3:
            return "standard"
        return "brief"
