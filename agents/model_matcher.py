"""
Model Matcher Agent

AI-powered model matching using MiMo API:
- Analyzes model topology and structure
- Recommends compatible replacement pairs
- Provides compatibility scores and suggestions
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

@dataclass
class ModelAnalysis:
    """Analysis result for a single model."""
    model_path: str
    model_name: str
    format: str
    vertex_count: int
    triangle_count: int
    bone_count: int
    bounds_min: tuple
    bounds_max: tuple
    has_skeleton: bool
    has_animations: bool
    issues: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

@dataclass
class MatchResult:
    """Result of model matching analysis."""
    compatible: bool
    score: float
    vertex_match_rate: float
    bone_match_rate: float
    size_ratio: float
    issues: List[str]
    recommendations: List[str]
    ai_analysis: Optional[str] = None

class ModelMatcherAgent:
    """
    Agent for AI-powered model matching.
    
    Uses MiMo API to analyze models and recommend compatible
    replacement pairs for game modding.
    
    Usage:
        agent = ModelMatcherAgent(mimo_client)
        analysis = agent.analyze_model("cody.fbx")
        match = agent.match_models("cody.fbx", "azusa.glb")
    """
    
    def __init__(self, mimo_client=None, config: Optional[Dict] = None):
        """
        Initialize the model matcher agent.
        
        Args:
            mimo_client: MiMo API client instance
            config: Optional configuration
        """
        self.mimo_client = mimo_client
        self.config = config or {}
        
        self._analysis_cache: Dict[str, ModelAnalysis] = {}
        
        logger.info("ModelMatcherAgent initialized")
    
    def analyze_model(self, model_path: str) -> ModelAnalysis:
        """
        Analyze a single model.
        
        Args:
            model_path: Path to the model file
            
        Returns:
            ModelAnalysis with model information
        """
        logger.info(f"Analyzing model: {model_path}")
        
        # Check cache
        if model_path in self._analysis_cache:
            return self._analysis_cache[model_path]
        
        # Load model (simplified)
        from pathlib import Path
        path = Path(model_path)
        
        analysis = ModelAnalysis(
            model_path=model_path,
            model_name=path.stem,
            format=path.suffix.lower(),
            vertex_count=0,
            triangle_count=0,
            bone_count=0,
            bounds_min=(0, 0, 0),
            bounds_max=(0, 0, 0),
            has_skeleton=False,
            has_animations=False
        )
        
        # Try to load and analyze
        try:
            if path.suffix.lower() == '.fbx':
                self._analyze_fbx(path, analysis)
            elif path.suffix.lower() in ['.glb', '.gltf']:
                self._analyze_glb(path, analysis)
        except Exception as e:
            analysis.issues.append(f"Failed to load model: {e}")
        
        # Cache result
        self._analysis_cache[model_path] = analysis
        
        logger.info(f"Analysis complete: {analysis.vertex_count} vertices, "
                   f"{analysis.bone_count} bones")
        
        return analysis
    
    def match_models(self, source_path: str, target_path: str) -> MatchResult:
        """
        Analyze compatibility between two models.
        
        Args:
            source_path: Path to source model
            target_path: Path to target model
            
        Returns:
            MatchResult with compatibility analysis
        """
        logger.info(f"Matching models: {source_path} -> {target_path}")
        
        # Analyze both models
        source = self.analyze_model(source_path)
        target = self.analyze_model(target_path)
        
        # Calculate compatibility metrics
        vertex_match_rate = self._calculate_vertex_match_rate(source, target)
        bone_match_rate = self._calculate_bone_match_rate(source, target)
        size_ratio = self._calculate_size_ratio(source, target)
        
        # Calculate overall score
        score = self._calculate_compatibility_score(
            vertex_match_rate, bone_match_rate, size_ratio
        )
        
        # Determine compatibility
        compatible = score >= 0.5
        
        # Generate issues and recommendations
        issues = []
        recommendations = []
        
        if vertex_match_rate < 0.5:
            issues.append("Low vertex count similarity")
            recommendations.append("Consider using a model with similar topology")
        
        if bone_match_rate < 0.5:
            issues.append("Low bone name match rate")
            recommendations.append("Skeleton retargeting recommended")
        
        if size_ratio > 2.0 or size_ratio < 0.5:
            issues.append("Significant size difference")
            recommendations.append("Scale adjustment may be needed")
        
        # Get AI analysis if available
        ai_analysis = None
        if self.mimo_client:
            ai_analysis = self._get_ai_analysis(source, target)
        
        result = MatchResult(
            compatible=compatible,
            score=score,
            vertex_match_rate=vertex_match_rate,
            bone_match_rate=bone_match_rate,
            size_ratio=size_ratio,
            issues=issues,
            recommendations=recommendations,
            ai_analysis=ai_analysis
        )
        
        logger.info(f"Match result: compatible={compatible}, score={score:.2f}")
        
        return result
    
    def find_best_matches(self, target_path: str,
                         candidate_paths: List[str],
                         top_n: int = 5) -> List[MatchResult]:
        """
        Find best matching models from candidates.
        
        Args:
            target_path: Path to target model
            candidate_paths: List of candidate model paths
            top_n: Number of top matches to return
            
        Returns:
            List of MatchResult sorted by score
        """
        logger.info(f"Finding best matches for {target_path}")
        
        results = []
        
        for candidate in candidate_paths:
            try:
                result = self.match_models(candidate, target_path)
                results.append(result)
            except Exception as e:
                logger.warning(f"Failed to match {candidate}: {e}")
        
        # Sort by score
        results.sort(key=lambda r: r.score, reverse=True)
        
        return results[:top_n]
    
    def process_analyze(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process analyze task from coordinator."""
        model_path = data.get("model_path")
        if not model_path:
            raise ValueError("model_path is required")
        
        analysis = self.analyze_model(model_path)
        
        return {
            "model_path": analysis.model_path,
            "vertex_count": analysis.vertex_count,
            "triangle_count": analysis.triangle_count,
            "bone_count": analysis.bone_count,
            "has_skeleton": analysis.has_skeleton,
            "issues": analysis.issues,
            "recommendations": analysis.recommendations
        }
    
    def process_match(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process match task from coordinator."""
        source_path = data.get("source_model")
        target_path = data.get("target_model")
        
        if not source_path or not target_path:
            raise ValueError("source_model and target_model are required")
        
        result = self.match_models(source_path, target_path)
        
        return {
            "compatible": result.compatible,
            "score": result.score,
            "vertex_match_rate": result.vertex_match_rate,
            "bone_match_rate": result.bone_match_rate,
            "size_ratio": result.size_ratio,
            "issues": result.issues,
            "recommendations": result.recommendations
        }
    
    def _analyze_fbx(self, path, analysis: ModelAnalysis):
        """Analyze FBX model."""
        try:
            import fbx
            import FbxCommon
            
            sdk_manager, scene = FbxCommon.InitializeSdkObjects()
            result = FbxCommon.LoadScene(sdk_manager, scene, str(path))
            
            if result:
                # Count meshes and vertices
                root = scene.GetRootNode()
                self._count_fbx_elements(root, analysis)
                
                # Check for animations
                if scene.GetSrcObjectCount() > 0:
                    analysis.has_animations = True
            
            sdk_manager.Destroy()
            
        except ImportError:
            # FBX SDK not available, use basic analysis
            analysis.issues.append("FBX SDK not available for detailed analysis")
    
    def _count_fbx_elements(self, node, analysis: ModelAnalysis):
        """Count elements in FBX node."""
        import fbx
        
        if node.GetNodeAttribute():
            attr_type = node.GetNodeAttribute().GetAttributeType()
            
            if attr_type == fbx.FbxNodeAttribute.eMesh:
                mesh = node.GetMesh()
                analysis.vertex_count += mesh.GetControlPointsCount()
                analysis.triangle_count += mesh.GetPolygonCount()
            
            elif attr_type == fbx.FbxNodeAttribute.eSkeleton:
                analysis.has_skeleton = True
                analysis.bone_count += 1
        
        # Recurse children
        for i in range(node.GetChildCount()):
            self._count_fbx_elements(node.GetChild(i), analysis)
    
    def _analyze_glb(self, path, analysis: ModelAnalysis):
        """Analyze GLB/GLTF model."""
        try:
            import pygltflib
            
            gltf = pygltflib.GLTF2().load(str(path))
            
            # Count meshes
            for mesh in gltf.meshes:
                for primitive in mesh.primitives:
                    if primitive.attributes.POSITION is not None:
                        accessor = gltf.accessors[primitive.attributes.POSITION]
                        analysis.vertex_count += accessor.count
                    
                    if primitive.indices is not None:
                        accessor = gltf.accessors[primitive.indices]
                        analysis.triangle_count += accessor.count // 3
            
            # Count bones
            for skin in gltf.skins:
                analysis.has_skeleton = True
                analysis.bone_count += len(skin.joints)
            
            # Check for animations
            if gltf.animations:
                analysis.has_animations = True
            
        except ImportError:
            analysis.issues.append("pygltflib not available for detailed analysis")
    
    def _calculate_vertex_match_rate(self, source: ModelAnalysis,
                                    target: ModelAnalysis) -> float:
        """Calculate vertex count match rate."""
        if source.vertex_count == 0 or target.vertex_count == 0:
            return 0.0
        
        ratio = min(source.vertex_count, target.vertex_count) / \
                max(source.vertex_count, target.vertex_count)
        
        return ratio
    
    def _calculate_bone_match_rate(self, source: ModelAnalysis,
                                   target: ModelAnalysis) -> float:
        """Calculate bone count match rate."""
        if not source.has_skeleton or not target.has_skeleton:
            return 1.0  # No skeleton to match
        
        if source.bone_count == 0 or target.bone_count == 0:
            return 0.0
        
        ratio = min(source.bone_count, target.bone_count) / \
                max(source.bone_count, target.bone_count)
        
        return ratio
    
    def _calculate_size_ratio(self, source: ModelAnalysis,
                              target: ModelAnalysis) -> float:
        """Calculate size ratio between models."""
        source_size = tuple(
            source.bounds_max[i] - source.bounds_min[i]
            for i in range(3)
        )
        target_size = tuple(
            target.bounds_max[i] - target.bounds_min[i]
            for i in range(3)
        )
        
        source_avg = sum(source_size) / 3
        target_avg = sum(target_size) / 3
        
        if source_avg == 0 or target_avg == 0:
            return 1.0
        
        return target_avg / source_avg
    
    def _calculate_compatibility_score(self, vertex_rate: float,
                                       bone_rate: float,
                                       size_ratio: float) -> float:
        """Calculate overall compatibility score."""
        # Weighted average
        score = (
            vertex_rate * 0.4 +
            bone_rate * 0.3 +
            (1.0 / (1.0 + abs(size_ratio - 1.0))) * 0.3
        )
        
        return min(max(score, 0.0), 1.0)
    
    def _get_ai_analysis(self, source: ModelAnalysis,
                         target: ModelAnalysis) -> Optional[str]:
        """Get AI analysis from MiMo."""
        if not self.mimo_client:
            return None
        
        try:
            import asyncio
            
            source_info = {
                "name": source.model_name,
                "format": source.format,
                "vertex_count": source.vertex_count,
                "triangle_count": source.triangle_count,
                "bone_count": source.bone_count
            }
            
            target_info = {
                "name": target.model_name,
                "format": target.format,
                "vertex_count": target.vertex_count,
                "triangle_count": target.triangle_count,
                "bone_count": target.bone_count
            }
            
            response = asyncio.get_event_loop().run_until_complete(
                self.mimo_client.analyze_model(source_info)
            )
            
            return response.content
            
        except Exception as e:
            logger.warning(f"Failed to get AI analysis: {e}")
            return None
