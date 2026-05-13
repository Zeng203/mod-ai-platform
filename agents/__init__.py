"""
Mod AI Platform - Agents Module
Multi-Agent System for AI-Driven Game Mod Development

This module provides multi-agent collaboration for:
- Task decomposition and coordination
- AI-powered model matching
- Skeleton adaptation suggestions
- Automated quality checking
"""

__version__ = "1.0.0"
__author__ = "Mod AI Team"

from .coordinator import AgentCoordinator
from .model_matcher import ModelMatcherAgent
from .skeleton_adapter import SkeletonAdapterAgent
from .quality_checker import QualityCheckerAgent
from .mimo_client import MiMoClient

__all__ = [
    "AgentCoordinator",
    "ModelMatcherAgent",
    "SkeletonAdapterAgent",
    "QualityCheckerAgent",
    "MiMoClient",
]
