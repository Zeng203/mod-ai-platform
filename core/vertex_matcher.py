"""
Vertex Matching Algorithms

Provides algorithms for matching vertices between different meshes.
Used for model replacement and bone weight transfer.
"""

import logging
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
import numpy as np
from scipy.spatial import KDTree, cKDTree

logger = logging.getLogger(__name__)

@dataclass
class VertexMatch:
    """Represents a match between two vertices."""
    source_index: int
    target_index: int
    distance: float
    normal_similarity: float = 1.0
    uv_similarity: float = 1.0
    confidence: float = 1.0

@dataclass
class MatchResult:
    """Result of a vertex matching operation."""
    matches: List[VertexMatch]
    unmatched_source: List[int]
    unmatched_target: List[int]
    average_distance: float
    match_rate: float

class VertexMatcher:
    """
    Vertex matching engine for mesh compatibility analysis.
    
    Provides multiple matching strategies:
    - Nearest neighbor matching
    - Normal-weighted matching
    - UV-aware matching
    - Hybrid matching
    
    Usage:
        matcher = VertexMatcher()
        result = matcher.match_vertices(source_positions, target_positions)
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the vertex matcher.
        
        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
        self.max_distance = self.config.get("max_distance", 0.1)
        self.normal_weight = self.config.get("normal_weight", 0.3)
        self.uv_weight = self.config.get("uv_weight", 0.2)
        self.position_weight = self.config.get("position_weight", 0.5)
        
        logger.info("VertexMatcher initialized")
    
    def match_nearest(self, source_positions: np.ndarray,
                      target_positions: np.ndarray,
                      max_distance: Optional[float] = None) -> MatchResult:
        """
        Match vertices using nearest neighbor search.
        
        Args:
            source_positions: Source vertex positions (N x 3)
            target_positions: Target vertex positions (M x 3)
            max_distance: Maximum matching distance
            
        Returns:
            MatchResult with matches and statistics
        """
        max_dist = max_distance or self.max_distance
        
        logger.info(f"Matching {len(source_positions)} -> {len(target_positions)} vertices")
        
        # Normalize positions
        source_norm = self._normalize_positions(source_positions)
        target_norm = self._normalize_positions(target_positions)
        
        # Build KD-tree for target
        tree = cKDTree(target_norm)
        
        # Find nearest neighbors
        distances, indices = tree.query(source_norm, k=1)
        
        # Create matches
        matches = []
        unmatched_source = []
        matched_targets: Set[int] = set()
        
        for src_idx, (dist, tgt_idx) in enumerate(zip(distances, indices)):
            if dist < max_dist:
                match = VertexMatch(
                    source_index=src_idx,
                    target_index=int(tgt_idx),
                    distance=float(dist),
                    confidence=1.0 - (dist / max_dist)
                )
                matches.append(match)
                matched_targets.add(int(tgt_idx))
            else:
                unmatched_source.append(src_idx)
        
        # Find unmatched targets
        unmatched_target = [i for i in range(len(target_positions)) 
                          if i not in matched_targets]
        
        # Calculate statistics
        if matches:
            avg_distance = sum(m.distance for m in matches) / len(matches)
        else:
            avg_distance = float('inf')
        
        match_rate = len(matches) / len(source_positions) if len(source_positions) > 0 else 0
        
        result = MatchResult(
            matches=matches,
            unmatched_source=unmatched_source,
            unmatched_target=unmatched_target,
            average_distance=avg_distance,
            match_rate=match_rate
        )
        
        logger.info(f"Matched {len(matches)}/{len(source_positions)} vertices "
                   f"(rate={match_rate:.1%})")
        
        return result
    
    def match_with_normals(self, source_positions: np.ndarray,
                           source_normals: np.ndarray,
                           target_positions: np.ndarray,
                           target_normals: np.ndarray) -> MatchResult:
        """
        Match vertices considering normal direction.
        
        Args:
            source_positions: Source vertex positions
            source_normals: Source vertex normals
            target_positions: Target vertex positions
            target_normals: Target vertex normals
            
        Returns:
            MatchResult with matches
        """
        logger.info("Matching with normal weighting...")
        
        # Normalize positions
        source_norm = self._normalize_positions(source_positions)
        target_norm = self._normalize_positions(target_positions)
        
        # Build combined feature vectors
        source_features = np.hstack([
            source_norm * self.position_weight,
            source_normals * self.normal_weight
        ])
        target_features = np.hstack([
            target_norm * self.position_weight,
            target_normals * self.normal_weight
        ])
        
        # Build KD-tree
        tree = cKDTree(target_features)
        
        # Find nearest neighbors
        distances, indices = tree.query(source_features, k=1)
        
        # Create matches
        matches = []
        unmatched_source = []
        matched_targets: Set[int] = set()
        
        for src_idx, (dist, tgt_idx) in enumerate(zip(distances, indices)):
            # Calculate normal similarity
            normal_sim = np.dot(source_normals[src_idx], target_normals[tgt_idx])
            normal_sim = (normal_sim + 1) / 2  # Normalize to [0, 1]
            
            if dist < self.max_distance * 2:
                match = VertexMatch(
                    source_index=src_idx,
                    target_index=int(tgt_idx),
                    distance=float(dist),
                    normal_similarity=float(normal_sim),
                    confidence=(1.0 - dist / (self.max_distance * 2)) * normal_sim
                )
                matches.append(match)
                matched_targets.add(int(tgt_idx))
            else:
                unmatched_source.append(src_idx)
        
        # Find unmatched targets
        unmatched_target = [i for i in range(len(target_positions)) 
                          if i not in matched_targets]
        
        # Calculate statistics
        if matches:
            avg_distance = sum(m.distance for m in matches) / len(matches)
        else:
            avg_distance = float('inf')
        
        match_rate = len(matches) / len(source_positions) if len(source_positions) > 0 else 0
        
        return MatchResult(
            matches=matches,
            unmatched_source=unmatched_source,
            unmatched_target=unmatched_target,
            average_distance=avg_distance,
            match_rate=match_rate
        )
    
    def match_with_uvs(self, source_positions: np.ndarray,
                       source_uvs: np.ndarray,
                       target_positions: np.ndarray,
                       target_uvs: np.ndarray) -> MatchResult:
        """
        Match vertices considering UV coordinates.
        
        Args:
            source_positions: Source vertex positions
            source_uvs: Source UV coordinates
            target_positions: Target vertex positions
            target_uvs: Target UV coordinates
            
        Returns:
            MatchResult with matches
        """
        logger.info("Matching with UV weighting...")
        
        # Normalize positions and UVs
        source_pos_norm = self._normalize_positions(source_positions)
        target_pos_norm = self._normalize_positions(target_positions)
        
        source_uv_norm = self._normalize_uvs(source_uvs)
        target_uv_norm = self._normalize_uvs(target_uvs)
        
        # Build combined feature vectors
        source_features = np.hstack([
            source_pos_norm * self.position_weight,
            source_uv_norm * self.uv_weight
        ])
        target_features = np.hstack([
            target_pos_norm * self.position_weight,
            target_uv_norm * self.uv_weight
        ])
        
        # Build KD-tree
        tree = cKDTree(target_features)
        
        # Find nearest neighbors
        distances, indices = tree.query(source_features, k=1)
        
        # Create matches
        matches = []
        unmatched_source = []
        matched_targets: Set[int] = set()
        
        for src_idx, (dist, tgt_idx) in enumerate(zip(distances, indices)):
            # Calculate UV similarity
            uv_dist = np.linalg.norm(source_uvs[src_idx] - target_uvs[tgt_idx])
            uv_sim = 1.0 / (1.0 + uv_dist)
            
            if dist < self.max_distance * 2:
                match = VertexMatch(
                    source_index=src_idx,
                    target_index=int(tgt_idx),
                    distance=float(dist),
                    uv_similarity=float(uv_sim),
                    confidence=(1.0 - dist / (self.max_distance * 2)) * uv_sim
                )
                matches.append(match)
                matched_targets.add(int(tgt_idx))
            else:
                unmatched_source.append(src_idx)
        
        # Find unmatched targets
        unmatched_target = [i for i in range(len(target_positions)) 
                          if i not in matched_targets]
        
        # Calculate statistics
        if matches:
            avg_distance = sum(m.distance for m in matches) / len(matches)
        else:
            avg_distance = float('inf')
        
        match_rate = len(matches) / len(source_positions) if len(source_positions) > 0 else 0
        
        return MatchResult(
            matches=matches,
            unmatched_source=unmatched_source,
            unmatched_target=unmatched_target,
            average_distance=avg_distance,
            match_rate=match_rate
        )
    
    def match_hybrid(self, source_positions: np.ndarray,
                     source_normals: Optional[np.ndarray] = None,
                     source_uvs: Optional[np.ndarray] = None,
                     target_positions: Optional[np.ndarray] = None,
                     target_normals: Optional[np.ndarray] = None,
                     target_uvs: Optional[np.ndarray] = None) -> MatchResult:
        """
        Match vertices using hybrid approach.
        
        Combines position, normal, and UV matching for best results.
        """
        logger.info("Matching with hybrid approach...")
        
        # Start with nearest neighbor matching
        result = self.match_nearest(source_positions, target_positions)
        
        # Refine with normals if available
        if source_normals is not None and target_normals is not None:
            normal_result = self.match_with_normals(
                source_positions, source_normals,
                target_positions, target_normals
            )
            
            # Merge results
            result = self._merge_results(result, normal_result)
        
        # Refine with UVs if available
        if source_uvs is not None and target_uvs is not None:
            uv_result = self.match_with_uvs(
                source_positions, source_uvs,
                target_positions, target_uvs
            )
            
            # Merge results
            result = self._merge_results(result, uv_result)
        
        return result
    
    def find_corresponding_regions(self, source_positions: np.ndarray,
                                   target_positions: np.ndarray,
                                   region_size: float = 0.1) -> Dict[int, List[int]]:
        """
        Find corresponding regions between meshes.
        
        Groups nearby vertices into regions and matches regions.
        
        Args:
            source_positions: Source vertex positions
            target_positions: Target vertex positions
            region_size: Size of each region
            
        Returns:
            Dictionary mapping source region indices to target vertex indices
        """
        logger.info("Finding corresponding regions...")
        
        # Cluster source vertices
        source_clusters = self._cluster_vertices(source_positions, region_size)
        target_clusters = self._cluster_vertices(target_positions, region_size)
        
        # Match clusters by centroid
        region_map = {}
        
        for src_cluster_idx, src_vertices in source_clusters.items():
            src_centroid = np.mean(source_positions[src_vertices], axis=0)
            
            best_match = -1
            best_distance = float('inf')
            
            for tgt_cluster_idx, tgt_vertices in target_clusters.items():
                tgt_centroid = np.mean(target_positions[tgt_vertices], axis=0)
                distance = np.linalg.norm(src_centroid - tgt_centroid)
                
                if distance < best_distance:
                    best_distance = distance
                    best_match = tgt_cluster_idx
            
            if best_match >= 0 and best_distance < region_size * 2:
                region_map[src_cluster_idx] = target_clusters[best_match]
        
        logger.info(f"Found {len(region_map)} corresponding regions")
        return region_map
    
    def _normalize_positions(self, positions: np.ndarray) -> np.ndarray:
        """Normalize positions to [0, 1] range."""
        min_pos = positions.min(axis=0)
        max_pos = positions.max(axis=0)
        size = max_pos - min_pos
        
        return (positions - min_pos) / np.maximum(size, 0.001)
    
    def _normalize_uvs(self, uvs: np.ndarray) -> np.ndarray:
        """Normalize UV coordinates."""
        min_uv = uvs.min(axis=0)
        max_uv = uvs.max(axis=0)
        size = max_uv - min_uv
        
        return (uvs - min_uv) / np.maximum(size, 0.001)
    
    def _cluster_vertices(self, positions: np.ndarray,
                          region_size: float) -> Dict[int, List[int]]:
        """Cluster vertices into regions."""
        clusters: Dict[Tuple[int, int, int], List[int]] = {}
        
        for i, pos in enumerate(positions):
            # Calculate grid cell
            cell = tuple(int(p / region_size) for p in pos)
            
            if cell not in clusters:
                clusters[cell] = []
            clusters[cell].append(i)
        
        # Convert to indexed dictionary
        return {i: vertices for i, vertices in enumerate(clusters.values())}
    
    def _merge_results(self, result1: MatchResult,
                       result2: MatchResult) -> MatchResult:
        """Merge two match results, keeping the best matches."""
        # Build lookup for result2
        result2_map = {m.source_index: m for m in result2.matches}
        
        merged_matches = []
        for m1 in result1.matches:
            if m1.source_index in result2_map:
                m2 = result2_map[m1.source_index]
                # Keep the match with higher confidence
                if m2.confidence > m1.confidence:
                    merged_matches.append(m2)
                else:
                    merged_matches.append(m1)
            else:
                merged_matches.append(m1)
        
        # Add matches from result2 that aren't in result1
        result1_sources = {m.source_index for m in result1.matches}
        for m2 in result2.matches:
            if m2.source_index not in result1_sources:
                merged_matches.append(m2)
        
        # Recalculate statistics
        if merged_matches:
            avg_distance = sum(m.distance for m in merged_matches) / len(merged_matches)
        else:
            avg_distance = float('inf')
        
        match_rate = len(merged_matches) / max(len(result1.unmatched_source) + len(result1.matches),
                                               len(result2.unmatched_source) + len(result2.matches))
        
        return MatchResult(
            matches=merged_matches,
            unmatched_source=result1.unmatched_source,
            unmatched_target=result1.unmatched_target,
            average_distance=avg_distance,
            match_rate=match_rate
        )
