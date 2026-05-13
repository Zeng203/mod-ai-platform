"""
Skeleton Retargeting System

Handles skeleton retargeting for UE4 game models, including:
- Bone mapping between different skeletons
- Animation transfer
- IK chain preservation
- Scale compensation
"""

import logging
import math
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

logger = logging.getLogger(__name__)

class BoneMappingStrategy(Enum):
    """Strategies for mapping bones between skeletons."""
    NAME_MATCH = "name_match"
    HIERARCHY = "hierarchy"
    POSITION = "position"
    HYBRID = "hybrid"

@dataclass
class BoneMapping:
    """Represents a mapping between source and target bones."""
    source_index: int
    target_index: int
    source_name: str
    target_name: str
    confidence: float
    position_offset: Tuple[float, float, float] = (0, 0, 0)
    rotation_offset: Tuple[float, float, float, float] = (0, 0, 0, 1)
    scale_factor: Tuple[float, float, float] = (1, 1, 1)

@dataclass
class RetargetResult:
    """Result of a skeleton retarget operation."""
    success: bool
    source_skeleton: str
    target_skeleton: str
    bone_mappings: List[BoneMapping]
    unmapped_source: List[str]
    unmapped_target: List[str]
    warnings: List[str]
    overall_confidence: float

@dataclass
class AnimationFrame:
    """Represents a single frame of animation."""
    bone_transforms: Dict[int, Tuple[Tuple[float, float, float],
                                       Tuple[float, float, float, float],
                                       Tuple[float, float, float]]]
    time: float

@dataclass
class Animation:
    """Represents a complete animation sequence."""
    name: str
    frames: List[AnimationFrame]
    duration: float
    fps: float
    loop: bool = True

class SkeletonRetarget:
    """
    Skeleton retargeting system for UE4 models.
    
    Provides functionality to:
    - Map bones between different skeleton structures
    - Transfer animations across skeletons
    - Handle scale differences
    - Preserve IK chains
    
    Usage:
        retarget = SkeletonRetarget()
        result = retarget.retarget(
            source_skeleton=source_skel,
            target_skeleton=target_skel,
            strategy=BoneMappingStrategy.HYBRID
        )
    """
    
    # Common bone name patterns
    BONE_PATTERNS = {
        "root": ["root", "pelvis", "hip", "hips"],
        "spine": ["spine", "spine_01", "spine_02", "spine_03", "spine1", "spine2", "spine3"],
        "head": ["head", "neck", "neck_01", "neck_02"],
        "left_arm": ["clavicle_l", "upperarm_l", "lowerarm_l", "hand_l",
                     "shoulder_l", "arm_l", "forearm_l"],
        "right_arm": ["clavicle_r", "upperarm_r", "lowerarm_r", "hand_r",
                      "shoulder_r", "arm_r", "forearm_r"],
        "left_leg": ["thigh_l", "calf_l", "foot_l", "ball_l",
                     "upperleg_l", "lowerleg_l", "ik_foot_l"],
        "right_leg": ["thigh_r", "calf_r", "foot_r", "ball_r",
                      "upperleg_r", "lowerleg_r", "ik_foot_r"],
        "fingers": ["thumb", "index", "middle", "ring", "pinky",
                    "finger_01", "finger_02", "finger_03"]
    }
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize the skeleton retarget system."""
        self.config = config or {}
        self.similarity_threshold = self.config.get("similarity_threshold", 0.6)
        self.preserve_ik = self.config.get("preserve_ik", True)
        self.scale_compensation = self.config.get("scale_compensation", True)
        
        logger.info("SkeletonRetarget initialized")
    
    def retarget(self, source: 'Skeleton', target: 'Skeleton',
                 strategy: BoneMappingStrategy = BoneMappingStrategy.HYBRID) -> RetargetResult:
        """
        Create bone mappings between source and target skeletons.
        
        Args:
            source: Source skeleton
            target: Target skeleton
            strategy: Mapping strategy to use
            
        Returns:
            RetargetResult with mappings and analysis
        """
        logger.info(f"Retargeting skeleton: {source.name} -> {target.name}")
        
        if strategy == BoneMappingStrategy.NAME_MATCH:
            mappings = self._map_by_name(source, target)
        elif strategy == BoneMappingStrategy.HIERARCHY:
            mappings = self._map_by_hierarchy(source, target)
        elif strategy == BoneMappingStrategy.POSITION:
            mappings = self._map_by_position(source, target)
        else:  # HYBRID
            mappings = self._map_hybrid(source, target)
        
        # Find unmapped bones
        mapped_source = {m.source_name for m in mappings}
        mapped_target = {m.target_name for m in mappings}
        
        unmapped_source = [b.name for b in source.bones if b.name not in mapped_source]
        unmapped_target = [b.name for b in target.bones if b.name not in mapped_target]
        
        # Calculate overall confidence
        if mappings:
            overall_confidence = sum(m.confidence for m in mappings) / len(mappings)
        else:
            overall_confidence = 0.0
        
        # Generate warnings
        warnings = []
        if unmapped_source:
            warnings.append(f"{len(unmapped_source)} source bones unmapped")
        if unmapped_target:
            warnings.append(f"{len(unmapped_target)} target bones unmapped")
        if overall_confidence < self.similarity_threshold:
            warnings.append(f"Low mapping confidence: {overall_confidence:.1%}")
        
        result = RetargetResult(
            success=len(mappings) > 0,
            source_skeleton=source.name,
            target_skeleton=target.name,
            bone_mappings=mappings,
            unmapped_source=unmapped_source,
            unmapped_target=unmapped_target,
            warnings=warnings,
            overall_confidence=overall_confidence
        )
        
        logger.info(f"Retarget complete: {len(mappings)} mappings, "
                   f"confidence={overall_confidence:.1%}")
        
        return result
    
    def transfer_animation(self, animation: Animation,
                          source: 'Skeleton', target: 'Skeleton',
                          mappings: List[BoneMapping]) -> Animation:
        """
        Transfer animation from source to target skeleton.
        
        Args:
            animation: Source animation
            source: Source skeleton
            target: Target skeleton
            mappings: Bone mappings from retarget()
            
        Returns:
            New animation for target skeleton
        """
        logger.info(f"Transferring animation: {animation.name}")
        
        # Build mapping lookup
        bone_map = {m.source_index: m for m in mappings}
        
        # Calculate scale factor
        scale = self._calculate_scale_factor(source, target, mappings)
        
        # Transfer frames
        new_frames = []
        for frame in animation.frames:
            new_transforms = {}
            
            for src_bone_idx, (pos, rot, scl) in frame.bone_transforms.items():
                if src_bone_idx in bone_map:
                    mapping = bone_map[src_bone_idx]
                    tgt_bone_idx = mapping.target_index
                    
                    # Apply position offset and scale
                    new_pos = (
                        pos[0] * scale[0] + mapping.position_offset[0],
                        pos[1] * scale[1] + mapping.position_offset[1],
                        pos[2] * scale[2] + mapping.position_offset[2]
                    )
                    
                    # Apply rotation offset
                    new_rot = self._multiply_quaternions(rot, mapping.rotation_offset)
                    
                    # Apply scale
                    new_scl = (
                        scl[0] * mapping.scale_factor[0],
                        scl[1] * mapping.scale_factor[1],
                        scl[2] * mapping.scale_factor[2]
                    )
                    
                    new_transforms[tgt_bone_idx] = (new_pos, new_rot, new_scl)
            
            new_frame = AnimationFrame(
                bone_transforms=new_transforms,
                time=frame.time
            )
            new_frames.append(new_frame)
        
        new_animation = Animation(
            name=f"{animation.name}_retargeted",
            frames=new_frames,
            duration=animation.duration,
            fps=animation.fps,
            loop=animation.loop
        )
        
        logger.info(f"Animation transferred: {len(new_frames)} frames")
        return new_animation
    
    def _map_by_name(self, source: 'Skeleton', target: 'Skeleton') -> List[BoneMapping]:
        """Map bones by name similarity."""
        mappings = []
        
        # Build name lookup
        target_by_name = {b.name.lower(): i for i, b in enumerate(target.bones)}
        
        for src_idx, src_bone in enumerate(source.bones):
            src_name_lower = src_bone.name.lower()
            
            # Try exact match
            if src_name_lower in target_by_name:
                tgt_idx = target_by_name[src_name_lower]
                mappings.append(BoneMapping(
                    source_index=src_idx,
                    target_index=tgt_idx,
                    source_name=src_bone.name,
                    target_name=target.bones[tgt_idx].name,
                    confidence=1.0
                ))
                continue
            
            # Try partial match
            for tgt_name, tgt_idx in target_by_name.items():
                if self._names_similar(src_name_lower, tgt_name):
                    mappings.append(BoneMapping(
                        source_index=src_idx,
                        target_index=tgt_idx,
                        source_name=src_bone.name,
                        target_name=target.bones[tgt_idx].name,
                        confidence=0.7
                    ))
                    break
        
        return mappings
    
    def _map_by_hierarchy(self, source: 'Skeleton', target: 'Skeleton') -> List[BoneMapping]:
        """Map bones by hierarchy position."""
        mappings = []
        
        # Build hierarchy paths
        source_paths = self._get_bone_paths(source)
        target_paths = self._get_bone_paths(target)
        
        # Match by path similarity
        for src_idx, src_path in source_paths.items():
            best_match = -1
            best_score = 0.0
            
            for tgt_idx, tgt_path in target_paths.items():
                score = self._path_similarity(src_path, tgt_path)
                if score > best_score:
                    best_score = score
                    best_match = tgt_idx
            
            if best_match >= 0 and best_score > 0.5:
                mappings.append(BoneMapping(
                    source_index=src_idx,
                    target_index=best_match,
                    source_name=source.bones[src_idx].name,
                    target_name=target.bones[best_match].name,
                    confidence=best_score
                ))
        
        return mappings
    
    def _map_by_position(self, source: 'Skeleton', target: 'Skeleton') -> List[BoneMapping]:
        """Map bones by 3D position similarity."""
        mappings = []
        
        # Calculate bone positions in world space
        source_positions = self._get_world_positions(source)
        target_positions = self._get_world_positions(target)
        
        # Normalize positions
        source_bounds = self._get_bounds(source_positions)
        target_bounds = self._get_bounds(target_positions)
        
        # Match by position
        for src_idx, src_pos in source_positions.items():
            src_norm = self._normalize_position(src_pos, source_bounds)
            
            best_match = -1
            best_dist = float('inf')
            
            for tgt_idx, tgt_pos in target_positions.items():
                tgt_norm = self._normalize_position(tgt_pos, target_bounds)
                dist = np.linalg.norm(np.array(src_norm) - np.array(tgt_norm))
                
                if dist < best_dist:
                    best_dist = dist
                    best_match = tgt_idx
            
            if best_match >= 0 and best_dist < 0.3:
                mappings.append(BoneMapping(
                    source_index=src_idx,
                    target_index=best_match,
                    source_name=source.bones[src_idx].name,
                    target_name=target.bones[best_match].name,
                    confidence=1.0 - best_dist
                ))
        
        return mappings
    
    def _map_hybrid(self, source: 'Skeleton', target: 'Skeleton') -> List[BoneMapping]:
        """Map bones using combined strategies."""
        # Get mappings from all strategies
        name_mappings = self._map_by_name(source, target)
        hierarchy_mappings = self._map_by_hierarchy(source, target)
        position_mappings = self._map_by_position(source, target)
        
        # Merge mappings with confidence weighting
        mapping_scores: Dict[Tuple[int, int], float] = {}
        mapping_data: Dict[Tuple[int, int], BoneMapping] = {}
        
        for m in name_mappings:
            key = (m.source_index, m.target_index)
            mapping_scores[key] = mapping_scores.get(key, 0) + m.confidence * 0.5
            mapping_data[key] = m
        
        for m in hierarchy_mappings:
            key = (m.source_index, m.target_index)
            mapping_scores[key] = mapping_scores.get(key, 0) + m.confidence * 0.3
            if key not in mapping_data:
                mapping_data[key] = m
        
        for m in position_mappings:
            key = (m.source_index, m.target_index)
            mapping_scores[key] = mapping_scores.get(key, 0) + m.confidence * 0.2
            if key not in mapping_data:
                mapping_data[key] = m
        
        # Select best mappings
        best_mappings = []
        used_targets: Set[int] = set()
        
        sorted_keys = sorted(mapping_scores.keys(), 
                           key=lambda k: mapping_scores[k], reverse=True)
        
        for key in sorted_keys:
            src_idx, tgt_idx = key
            if tgt_idx in used_targets:
                continue
            
            mapping = mapping_data[key]
            mapping.confidence = min(mapping_scores[key], 1.0)
            best_mappings.append(mapping)
            used_targets.add(tgt_idx)
        
        return best_mappings
    
    def _names_similar(self, name1: str, name2: str) -> bool:
        """Check if two bone names are similar."""
        # Remove common prefixes/suffixes
        clean1 = name1.replace("_l", "").replace("_r", "").replace("_01", "")
        clean2 = name2.replace("_l", "").replace("_r", "").replace("_01", "")
        
        # Check if one contains the other
        if clean1 in clean2 or clean2 in clean1:
            return True
        
        # Check common patterns
        for pattern_group in self.BONE_PATTERNS.values():
            if any(p in name1 for p in pattern_group) and \
               any(p in name2 for p in pattern_group):
                return True
        
        return False
    
    def _get_bone_paths(self, skeleton: 'Skeleton') -> Dict[int, List[str]]:
        """Get hierarchical paths for all bones."""
        paths = {}
        
        for i, bone in enumerate(skeleton.bones):
            path = [bone.name]
            current = bone.parent_index
            while current >= 0:
                path.append(skeleton.bones[current].name)
                current = skeleton.bones[current].parent_index
            paths[i] = list(reversed(path))
        
        return paths
    
    def _path_similarity(self, path1: List[str], path2: List[str]) -> float:
        """Calculate similarity between two bone paths."""
        if not path1 or not path2:
            return 0.0
        
        # Compare from the end (leaf bones are more important)
        matches = 0
        max_len = max(len(path1), len(path2))
        
        for i in range(1, min(len(path1), len(path2)) + 1):
            if self._names_similar(path1[-i], path2[-i]):
                matches += 1
            else:
                break
        
        return matches / max_len
    
    def _get_world_positions(self, skeleton: 'Skeleton') -> Dict[int, Tuple[float, float, float]]:
        """Calculate world positions for all bones."""
        positions = {}
        
        for i, bone in enumerate(skeleton.bones):
            if bone.parent_index < 0:
                positions[i] = bone.position
            else:
                parent_pos = positions.get(bone.parent_index, (0, 0, 0))
                positions[i] = (
                    parent_pos[0] + bone.position[0],
                    parent_pos[1] + bone.position[1],
                    parent_pos[2] + bone.position[2]
                )
        
        return positions
    
    def _get_bounds(self, positions: Dict[int, Tuple[float, float, float]]) -> Tuple:
        """Get bounding box of positions."""
        if not positions:
            return ((0, 0, 0), (0, 0, 0))
        
        pos_array = np.array(list(positions.values()))
        return (tuple(pos_array.min(axis=0)), tuple(pos_array.max(axis=0)))
    
    def _normalize_position(self, pos: Tuple[float, float, float],
                           bounds: Tuple) -> Tuple[float, float, float]:
        """Normalize position to [0, 1] range."""
        min_pos, max_pos = bounds
        size = tuple(max_pos[i] - min_pos[i] for i in range(3))
        
        return tuple(
            (pos[i] - min_pos[i]) / max(size[i], 0.001)
            for i in range(3)
        )
    
    def _calculate_scale_factor(self, source: 'Skeleton', target: 'Skeleton',
                               mappings: List[BoneMapping]) -> Tuple[float, float, float]:
        """Calculate scale factor between skeletons."""
        if not mappings:
            return (1.0, 1.0, 1.0)
        
        source_positions = self._get_world_positions(source)
        target_positions = self._get_world_positions(target)
        
        source_sizes = []
        target_sizes = []
        
        for mapping in mappings[:5]:  # Use first 5 mappings
            src_pos = source_positions.get(mapping.source_index)
            tgt_pos = target_positions.get(mapping.target_index)
            
            if src_pos and tgt_pos:
                source_sizes.append(max(abs(x) for x in src_pos))
                target_sizes.append(max(abs(x) for x in tgt_pos))
        
        if source_sizes and target_sizes:
            avg_source = sum(source_sizes) / len(source_sizes)
            avg_target = sum(target_sizes) / len(target_sizes)
            
            if avg_source > 0:
                scale = avg_target / avg_source
                return (scale, scale, scale)
        
        return (1.0, 1.0, 1.0)
    
    def _multiply_quaternions(self, q1: Tuple[float, float, float, float],
                              q2: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        """Multiply two quaternions."""
        x1, y1, z1, w1 = q1
        x2, y2, z2, w2 = q2
        
        return (
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
            w1*w2 - x1*x2 - y1*y2 - z1*z2
        )
