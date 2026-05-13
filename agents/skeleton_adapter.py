"""
Skeleton Adapter Agent

AI-powered skeleton adaptation using MiMo API:
- Analyzes skeleton structures
- Suggests bone mappings
- Provides retargeting recommendations
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

@dataclass
class BoneInfo:
    """Information about a bone."""
    name: str
    parent_name: Optional[str]
    index: int
    depth: int
    children: List[str] = field(default_factory=list)

@dataclass
class SkeletonAnalysis:
    """Analysis result for a skeleton."""
    skeleton_name: str
    bone_count: int
    bones: List[BoneInfo]
    root_bones: List[str]
    chains: List[List[str]]
    has_ik: bool
    naming_convention: str
    issues: List[str] = field(default_factory=list)

@dataclass
class BoneMapping:
    """Mapping between source and target bones."""
    source_bone: str
    target_bone: str
    confidence: float
    mapping_type: str  # "exact", "similar", "estimated"
    notes: Optional[str] = None

@dataclass
class RetargetResult:
    """Result of skeleton retargeting analysis."""
    source_analysis: SkeletonAnalysis
    target_analysis: SkeletonAnalysis
    mappings: List[BoneMapping]
    unmapped_source: List[str]
    unmapped_target: List[str]
    overall_confidence: float
    recommendations: List[str]
    ai_suggestions: Optional[str] = None

class SkeletonAdapterAgent:
    """
    Agent for AI-powered skeleton adaptation.
    
    Uses MiMo API to analyze skeletons and suggest optimal
    bone mappings for retargeting.
    
    Usage:
        agent = SkeletonAdapterAgent(mimo_client)
        analysis = agent.analyze_skeleton(skeleton_data)
        result = agent.retarget(source_skeleton, target_skeleton)
    """
    
    # Common bone naming patterns
    BONE_PATTERNS = {
        "root": ["root", "pelvis", "hip", "hips", "origin"],
        "spine": ["spine", "spine_01", "spine_02", "spine_03", "spine1", "spine2"],
        "head": ["head", "neck", "neck_01", "neck_02", "jaw"],
        "left_arm": ["clavicle_l", "upperarm_l", "lowerarm_l", "hand_l",
                     "shoulder_l", "arm_l", "forearm_l", "finger_thumb_l"],
        "right_arm": ["clavicle_r", "upperarm_r", "lowerarm_r", "hand_r",
                      "shoulder_r", "arm_r", "forearm_r", "finger_thumb_r"],
        "left_leg": ["thigh_l", "calf_l", "foot_l", "ball_l",
                     "upperleg_l", "lowerleg_l", "toe_l"],
        "right_leg": ["thigh_r", "calf_r", "foot_r", "ball_r",
                      "upperleg_r", "lowerleg_r", "toe_r"]
    }
    
    def __init__(self, mimo_client=None, config: Optional[Dict] = None):
        """
        Initialize the skeleton adapter agent.
        
        Args:
            mimo_client: MiMo API client instance
            config: Optional configuration
        """
        self.mimo_client = mimo_client
        self.config = config or {}
        
        self._analysis_cache: Dict[str, SkeletonAnalysis] = {}
        
        logger.info("SkeletonAdapterAgent initialized")
    
    def analyze_skeleton(self, skeleton_data: Dict[str, Any]) -> SkeletonAnalysis:
        """
        Analyze a skeleton structure.
        
        Args:
            skeleton_data: Skeleton data dictionary
            
        Returns:
            SkeletonAnalysis with skeleton information
        """
        skeleton_name = skeleton_data.get("name", "unknown")
        logger.info(f"Analyzing skeleton: {skeleton_name}")
        
        # Check cache
        if skeleton_name in self._analysis_cache:
            return self._analysis_cache[skeleton_name]
        
        bones_data = skeleton_data.get("bones", [])
        
        # Parse bones
        bones = []
        root_bones = []
        chains = []
        
        for i, bone_data in enumerate(bones_data):
            if isinstance(bone_data, str):
                bone = BoneInfo(
                    name=bone_data,
                    parent_name=None,
                    index=i,
                    depth=0
                )
            else:
                bone = BoneInfo(
                    name=bone_data.get("name", f"bone_{i}"),
                    parent_name=bone_data.get("parent"),
                    index=i,
                    depth=bone_data.get("depth", 0)
                )
            
            bones.append(bone)
            
            if bone.parent_name is None:
                root_bones.append(bone.name)
        
        # Build hierarchy
        bone_map = {b.name: b for b in bones}
        for bone in bones:
            if bone.parent_name and bone.parent_name in bone_map:
                parent = bone_map[bone.parent_name]
                parent.children.append(bone.name)
        
        # Find chains
        chains = self._find_chains(bones, root_bones)
        
        # Detect naming convention
        naming_convention = self._detect_naming_convention(bones)
        
        # Check for IK
        has_ik = self._detect_ik_bones(bones)
        
        # Generate analysis
        analysis = SkeletonAnalysis(
            skeleton_name=skeleton_name,
            bone_count=len(bones),
            bones=bones,
            root_bones=root_bones,
            chains=chains,
            has_ik=has_ik,
            naming_convention=naming_convention
        )
        
        # Cache result
        self._analysis_cache[skeleton_name] = analysis
        
        logger.info(f"Skeleton analysis: {len(bones)} bones, "
                   f"convention={naming_convention}")
        
        return analysis
    
    def retarget(self, source_data: Dict[str, Any],
                 target_data: Dict[str, Any]) -> RetargetResult:
        """
        Analyze retargeting between two skeletons.
        
        Args:
            source_data: Source skeleton data
            target_data: Target skeleton data
            
        Returns:
            RetargetResult with mapping analysis
        """
        logger.info("Analyzing skeleton retargeting...")
        
        # Analyze both skeletons
        source = self.analyze_skeleton(source_data)
        target = self.analyze_skeleton(target_data)
        
        # Generate mappings
        mappings = self._generate_mappings(source, target)
        
        # Find unmapped bones
        mapped_source = {m.source_bone for m in mappings}
        mapped_target = {m.target_bone for m in mappings}
        
        unmapped_source = [b.name for b in source.bones 
                          if b.name not in mapped_source]
        unmapped_target = [b.name for b in target.bones 
                          if b.name not in mapped_target]
        
        # Calculate confidence
        if mappings:
            overall_confidence = sum(m.confidence for m in mappings) / len(mappings)
        else:
            overall_confidence = 0.0
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            source, target, mappings, unmapped_source, unmapped_target
        )
        
        # Get AI suggestions if available
        ai_suggestions = None
        if self.mimo_client:
            ai_suggestions = self._get_ai_suggestions(source, target)
        
        result = RetargetResult(
            source_analysis=source,
            target_analysis=target,
            mappings=mappings,
            unmapped_source=unmapped_source,
            unmapped_target=unmapped_target,
            overall_confidence=overall_confidence,
            recommendations=recommendations,
            ai_suggestions=ai_suggestions
        )
        
        logger.info(f"Retarget analysis: {len(mappings)} mappings, "
                   f"confidence={overall_confidence:.1%}")
        
        return result
    
    def process_analyze(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process analyze task from coordinator."""
        skeleton_data = data.get("skeleton_data") or data
        analysis = self.analyze_skeleton(skeleton_data)
        
        return {
            "skeleton_name": analysis.skeleton_name,
            "bone_count": analysis.bone_count,
            "root_bones": analysis.root_bones,
            "naming_convention": analysis.naming_convention,
            "has_ik": analysis.has_ik,
            "chains": analysis.chains,
            "issues": analysis.issues
        }
    
    def process_retarget(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process retarget task from coordinator."""
        source_data = data.get("source_skeleton")
        target_data = data.get("target_skeleton")
        
        if not source_data or not target_data:
            raise ValueError("source_skeleton and target_skeleton are required")
        
        result = self.retarget(source_data, target_data)
        
        return {
            "mappings": [
                {
                    "source": m.source_bone,
                    "target": m.target_bone,
                    "confidence": m.confidence,
                    "type": m.mapping_type
                }
                for m in result.mappings
            ],
            "unmapped_source": result.unmapped_source,
            "unmapped_target": result.unmapped_target,
            "overall_confidence": result.overall_confidence,
            "recommendations": result.recommendations
        }
    
    def _find_chains(self, bones: List[BoneInfo],
                     root_bones: List[str]) -> List[List[str]]:
        """Find bone chains from roots to leaves."""
        chains = []
        bone_map = {b.name: b for b in bones}
        
        def traverse_chain(bone_name: str, current_chain: List[str]):
            bone = bone_map.get(bone_name)
            if not bone:
                return
            
            current_chain.append(bone_name)
            
            if not bone.children:
                # Leaf node - save chain
                chains.append(current_chain.copy())
            else:
                for child in bone.children:
                    traverse_chain(child, current_chain)
            
            current_chain.pop()
        
        for root in root_bones:
            traverse_chain(root, [])
        
        return chains
    
    def _detect_naming_convention(self, bones: List[BoneInfo]) -> str:
        """Detect bone naming convention."""
        names = [b.name.lower() for b in bones]
        
        # Check for UE4 convention
        ue4_patterns = ["_l", "_r", "_01", "_02", "spine_", "clavicle_"]
        ue4_score = sum(1 for n in names for p in ue4_patterns if p in n)
        
        # Check for Unity convention
        unity_patterns = ["left ", "right ", "upper ", "lower "]
        unity_score = sum(1 for n in names for p in unity_patterns if p in n)
        
        # Check for VRM convention
        vrm_patterns = ["left", "right", "hips", "spine", "upperarm"]
        vrm_score = sum(1 for n in names for p in vrm_patterns if p in n)
        
        scores = {
            "UE4": ue4_score,
            "Unity": unity_score,
            "VRM": vrm_score
        }
        
        if max(scores.values()) == 0:
            return "Unknown"
        
        return max(scores, key=scores.get)
    
    def _detect_ik_bones(self, bones: List[BoneInfo]) -> bool:
        """Detect if skeleton has IK bones."""
        ik_patterns = ["ik_", "effector", "target", "pole"]
        
        for bone in bones:
            if any(p in bone.name.lower() for p in ik_patterns):
                return True
        
        return False
    
    def _generate_mappings(self, source: SkeletonAnalysis,
                          target: SkeletonAnalysis) -> List[BoneMapping]:
        """Generate bone mappings between skeletons."""
        mappings = []
        
        # Build name lookup
        target_names = {b.name.lower(): b.name for b in target.bones}
        
        for src_bone in source.bones:
            src_lower = src_bone.name.lower()
            
            # Try exact match
            if src_lower in target_names:
                mappings.append(BoneMapping(
                    source_bone=src_bone.name,
                    target_bone=target_names[src_lower],
                    confidence=1.0,
                    mapping_type="exact"
                ))
                continue
            
            # Try pattern matching
            best_match = None
            best_score = 0.0
            
            for tgt_bone in target.bones:
                score = self._calculate_bone_similarity(src_bone, tgt_bone)
                if score > best_score:
                    best_score = score
                    best_match = tgt_bone
            
            if best_match and best_score > 0.5:
                mappings.append(BoneMapping(
                    source_bone=src_bone.name,
                    target_bone=best_match.name,
                    confidence=best_score,
                    mapping_type="similar" if best_score > 0.7 else "estimated"
                ))
        
        return mappings
    
    def _calculate_bone_similarity(self, bone1: BoneInfo,
                                   bone2: BoneInfo) -> float:
        """Calculate similarity between two bones."""
        name1 = bone1.name.lower()
        name2 = bone2.name.lower()
        
        # Check for common patterns
        for category, patterns in self.BONE_PATTERNS.items():
            match1 = any(p in name1 for p in patterns)
            match2 = any(p in name2 for p in patterns)
            
            if match1 and match2:
                # Same category - high similarity
                return 0.8
        
        # Check for partial name match
        if name1 in name2 or name2 in name1:
            return 0.7
        
        # Check for common suffixes/prefixes
        common_parts = set()
        for part in ["_l", "_r", "_left", "_right", "left_", "right_"]:
            if part in name1:
                common_parts.add(part)
            if part in name2:
                common_parts.add(part)
        
        if common_parts:
            return 0.5
        
        return 0.0
    
    def _generate_recommendations(self, source: SkeletonAnalysis,
                                  target: SkeletonAnalysis,
                                  mappings: List[BoneMapping],
                                  unmapped_source: List[str],
                                  unmapped_target: List[str]) -> List[str]:
        """Generate recommendations for retargeting."""
        recommendations = []
        
        if len(mappings) < source.bone_count * 0.5:
            recommendations.append(
                "Low mapping rate. Consider using AI-assisted bone mapping."
            )
        
        if unmapped_source:
            recommendations.append(
                f"{len(unmapped_source)} source bones unmapped. "
                "These bones will not be retargeted."
            )
        
        if unmapped_target:
            recommendations.append(
                f"{len(unmapped_target)} target bones unmapped. "
                "These bones will retain their original animation."
            )
        
        if source.naming_convention != target.naming_convention:
            recommendations.append(
                f"Different naming conventions: {source.naming_convention} -> "
                f"{target.naming_convention}. Manual review recommended."
            )
        
        if source.has_ik and not target.has_ik:
            recommendations.append(
                "Source has IK bones but target doesn't. "
                "IK animation may not transfer correctly."
            )
        
        return recommendations
    
    def _get_ai_suggestions(self, source: SkeletonAnalysis,
                           target: SkeletonAnalysis) -> Optional[str]:
        """Get AI suggestions from MiMo."""
        if not self.mimo_client:
            return None
        
        try:
            import asyncio
            
            source_skeleton = {
                "name": source.skeleton_name,
                "bones": [{"name": b.name, "parent": b.parent_name} 
                         for b in source.bones]
            }
            
            target_skeleton = {
                "name": target.skeleton_name,
                "bones": [{"name": b.name, "parent": b.parent_name} 
                         for b in target.bones]
            }
            
            response = asyncio.get_event_loop().run_until_complete(
                self.mimo_client.suggest_bone_mapping(source_skeleton, target_skeleton)
            )
            
            return response.content
            
        except Exception as e:
            logger.warning(f"Failed to get AI suggestions: {e}")
            return None
