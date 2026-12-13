"""NEXUS-CORE: Unified Experience Learning research implementation."""

__version__ = "0.1.0"

from .causal import EffectEstimate, InterventionRecord, estimate_paired_effect
from .eam import ReviewSignals, score_experience
from .experience import Experience
from .knowledge import Claim, KnowledgeGraph
from .memory import EpisodicMemory, MemorySummary
from .world_model import Rollout, ScenarioRollout, UELWorldModel

__all__ = [
    "Claim",
    "EffectEstimate",
    "Experience",
    "EpisodicMemory",
    "InterventionRecord",
    "KnowledgeGraph",
    "MemorySummary",
    "ReviewSignals",
    "Rollout",
    "ScenarioRollout",
    "UELWorldModel",
    "estimate_paired_effect",
    "score_experience",
]
