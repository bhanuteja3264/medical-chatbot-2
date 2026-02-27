"""
Multi-Agent System – 12 Layers.

L1:  LearningAgent          – MedGemma inference
L2:  HumanInLoopAgent       – confidence-gated physician escalation
L3:  MultiAgentCoordinator  – parallel specialist dispatch
L4:  EnvironmentStateAgent  – patient timeline from EventLog
L5:  DecisionMakerAgent     – response depth selection
L6:  AbductiveReasoningAgent – hypothesis generation from CNM
L7:  RLFeedbackAgent        – REINFORCE policy updates
L8:  OntologyAgent          – SNOMED / ICD mapping
L9:  DialogueContextAgent   – cross-session continuity
L10: ParallelTaskAgent      – DAG task decomposition
L11: DialogueManagerAgent   – turn management & formatting
L12: P2PMeshAgent           – direct agent-to-agent messaging

Orchestrator ties them all together.
"""

from agents.base_agent import BaseAgent, AgentMessage
from agents.orchestrator import LearningAgent, HumanInLoopAgent, Orchestrator

__all__ = [
    "BaseAgent",
    "AgentMessage",
    "LearningAgent",
    "HumanInLoopAgent",
    "Orchestrator",
]
