"""
L7 – Reinforcement Learning Feedback Agent.

Implements a simple **REINFORCE**-style policy gradient mechanism that
learns from physician feedback scores to improve response quality
over time.

Architecture:

* Maintains a lightweight policy network (logistic regression over
  hand-crafted features) that predicts response quality.
* Physician feedback (0-1 score) is used as the reward signal.
* Policy parameters are updated via gradient ascent on
  ``log_prob * reward``.
* A running baseline (exponential moving average) reduces variance.

In production this would be replaced by a proper RL library (e.g.
``stable-baselines3``), but the current implementation demonstrates
the feedback loop without heavy dependencies.
"""

from __future__ import annotations

import math
import time
from typing import Any

import structlog

from agents.base_agent import BaseAgent, AgentMessage

logger = structlog.get_logger(__name__)


class RLFeedbackAgent(BaseAgent):
    """L7: REINFORCE policy updates from physician feedback."""

    def __init__(self) -> None:
        super().__init__("L7_RLFeedback")

        # Simple linear policy weights (feature_name → weight)
        self.weights: dict[str, float] = {
            "response_length": 0.0,
            "has_citations": 0.0,
            "has_hypotheses": 0.0,
            "confidence": 0.0,
            "specialist_count": 0.0,
        }
        self.bias: float = 0.0
        self.learning_rate: float = 0.01
        self.baseline: float = 0.5  # running reward baseline (EMA)
        self.baseline_decay: float = 0.95

        # Feedback history for analysis
        self.feedback_log: list[dict[str, Any]] = []

    # -- Agent entry-point ------------------------------------------------

    async def run(self, message: AgentMessage) -> AgentMessage:
        """Score the current response and record for policy updates.

        Reads ``payload.response``, ``payload.confidence``, etc.

        Writes:
        * ``payload.rl_quality_score`` – predicted quality (0-1).
        * ``payload.rl_features`` – feature vector used for scoring.
        """
        features = self._extract_features(message.payload)
        quality = self._predict_quality(features)

        message.payload["rl_quality_score"] = round(quality, 4)
        message.payload["rl_features"] = features

        self.log.info("rl_score", quality=round(quality, 4))
        return message

    # -- Feedback ingestion -----------------------------------------------

    def receive_feedback(
        self,
        trace_id: str,
        reward: float,
        features: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Process physician feedback and update policy.

        Parameters
        ----------
        trace_id:
            Trace identifier for the original query.
        reward:
            Physician score 0-1 (1 = excellent, 0 = poor).
        features:
            Feature vector from the original response. If ``None``, uses
            a default feature vector.

        Returns
        -------
        dict
            Update summary with old and new weights.
        """
        if features is None:
            features = {k: 0.5 for k in self.weights}

        old_weights = dict(self.weights)

        # REINFORCE update: Δw = lr * (reward - baseline) * features
        advantage = reward - self.baseline
        for feat_name, feat_val in features.items():
            if feat_name in self.weights:
                self.weights[feat_name] += (
                    self.learning_rate * advantage * feat_val
                )

        self.bias += self.learning_rate * advantage

        # Update baseline (exponential moving average)
        self.baseline = (
            self.baseline_decay * self.baseline
            + (1 - self.baseline_decay) * reward
        )

        # Log feedback
        record = {
            "trace_id": trace_id,
            "reward": reward,
            "advantage": round(advantage, 4),
            "timestamp": time.time(),
            "weights_before": old_weights,
            "weights_after": dict(self.weights),
        }
        self.feedback_log.append(record)

        self.log.info(
            "rl_update",
            reward=reward,
            advantage=round(advantage, 4),
            baseline=round(self.baseline, 4),
        )
        return record

    # -- Feature extraction -----------------------------------------------

    def _extract_features(self, payload: dict[str, Any]) -> dict[str, float]:
        """Extract hand-crafted features from response payload."""
        response = str(payload.get("response", ""))
        return {
            "response_length": min(len(response) / 2000.0, 1.0),
            "has_citations": 1.0 if "[MIMIC" in response or "[ICD" in response or "[SNOMED" in response else 0.0,
            "has_hypotheses": 1.0 if payload.get("hypotheses") else 0.0,
            "confidence": float(payload.get("confidence", 0.5)),
            "specialist_count": min(
                len(payload.get("specialists_consulted", [])) / 4.0, 1.0
            ),
        }

    # -- Quality prediction -----------------------------------------------

    def _predict_quality(self, features: dict[str, float]) -> float:
        """Predict response quality using the linear policy."""
        logit = self.bias
        for feat_name, feat_val in features.items():
            logit += self.weights.get(feat_name, 0.0) * feat_val
        # Sigmoid activation
        return 1.0 / (1.0 + math.exp(-logit))

    # -- Analysis ---------------------------------------------------------

    def get_policy_summary(self) -> dict[str, Any]:
        """Return current policy state for monitoring."""
        return {
            "weights": dict(self.weights),
            "bias": self.bias,
            "baseline": self.baseline,
            "total_feedback": len(self.feedback_log),
            "avg_reward": (
                sum(r["reward"] for r in self.feedback_log)
                / len(self.feedback_log)
                if self.feedback_log
                else 0.0
            ),
        }
