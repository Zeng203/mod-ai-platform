"""
Mod AI Platform - Core Module
UE4 Game Mod Development Engine

This module provides core functionality for:
- PAK file parsing (UE4 v7-v11)
- Model replacement and mesh processing
- Skeleton retargeting and bone mapping
- Asset management and metadata tracking
"""

__version__ = "1.0.0"
__author__ = "Mod AI Team"

from .pak_parser import PAKParser
from .model_replacer import ModelReplacer
from .skeleton_retarget import SkeletonRetarget
from .asset_manager import AssetManager

__all__ = [
    "PAKParser",
    "ModelReplacer", 
    "SkeletonRetarget",
    "AssetManager",
]
