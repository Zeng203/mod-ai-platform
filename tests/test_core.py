"""
Mod AI Platform - Test Suite

Unit tests for core modules:
- PAK Parser
- Model Replacer
- Skeleton Retarget
- Asset Manager
- Vertex Matcher
"""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# Import modules to test
from core.pak_parser import PAKParser, PAKEntry, PAKVersion
from core.model_replacer import ModelReplacer, Mesh, Vertex, Triangle, Skeleton, Bone
from core.skeleton_retarget import SkeletonRetarget, BoneMappingStrategy
from core.asset_manager import AssetManager, AssetType
from core.vertex_matcher import VertexMatcher


# ============================================================
#  PAK Parser Tests
# ============================================================

class TestPAKParser:
    """Tests for PAKParser class."""
    
    def test_init(self):
        """Test parser initialization."""
        parser = PAKParser()
        assert parser.encryption_key is None
        assert parser._entry_cache == {}
    
    def test_init_with_key(self):
        """Test parser initialization with encryption key."""
        key = b'0' * 32
        parser = PAKParser(encryption_key=key)
        assert parser.encryption_key == key
    
    def test_read_info_not_found(self, tmp_path):
        """Test reading info from non-existent file."""
        parser = PAKParser()
        
        with pytest.raises(FileNotFoundError):
            parser.read_info(str(tmp_path / "nonexistent.pak"))
    
    def test_read_info_invalid(self, tmp_path):
        """Test reading info from invalid file."""
        pak_file = tmp_path / "invalid.pak"
        pak_file.write_bytes(b"not a pak file")
        
        parser = PAKParser()
        
        with pytest.raises(ValueError, match="Invalid PAK file"):
            parser.read_info(str(pak_file))
    
    def test_list_files_empty(self):
        """Test listing files from empty parser."""
        parser = PAKParser()
        
        # Mock the _get_entries method
        parser._get_entries = Mock(return_value={})
        
        files = parser.list_files("dummy.pak")
        assert files == []
    
    def test_list_files_with_pattern(self):
        """Test listing files with pattern filter."""
        parser = PAKParser()
        
        entries = {
            "mesh/character.fbx": PAKEntry(
                filename="mesh/character.fbx",
                offset=0, size=100, compressed_size=100,
                flags=0, compression_method=0
            ),
            "texture/diffuse.png": PAKEntry(
                filename="texture/diffuse.png",
                offset=100, size=200, compressed_size=200,
                flags=0, compression_method=0
            )
        }
        
        parser._get_entries = Mock(return_value=entries)
        
        # Test pattern matching
        mesh_files = parser.list_files("dummy.pak", pattern="*.fbx")
        assert len(mesh_files) == 1
        assert "mesh/character.fbx" in mesh_files
    
    def test_extract_file_not_found(self):
        """Test extracting non-existent file."""
        parser = PAKParser()
        parser._get_entries = Mock(return_value={})
        
        with pytest.raises(KeyError):
            parser.extract_file("dummy.pak", "nonexistent.txt", "/tmp")
    
    def test_find_character_files(self):
        """Test finding character-related files."""
        parser = PAKParser()
        
        entries = {
            "Characters/Cody/Mesh.fbx": PAKEntry(
                filename="Characters/Cody/Mesh.fbx",
                offset=0, size=100, compressed_size=100,
                flags=0, compression_method=0
            ),
            "Characters/Cody/Skeleton.fbx": PAKEntry(
                filename="Characters/Cody/Skeleton.fbx",
                offset=100, size=50, compressed_size=50,
                flags=0, compression_method=0
            ),
            "Characters/May/Mesh.fbx": PAKEntry(
                filename="Characters/May/Mesh.fbx",
                offset=150, size=100, compressed_size=100,
                flags=0, compression_method=0
            )
        }
        
        parser._get_entries = Mock(return_value=entries)
        
        result = parser.find_character_files("dummy.pak", "cody")
        
        assert len(result["meshes"]) == 1
        assert len(result["skeletons"]) == 1


# ============================================================
#  Model Replacer Tests
# ============================================================

class TestModelReplacer:
    """Tests for ModelReplacer class."""
    
    def test_init(self):
        """Test replacer initialization."""
        replacer = ModelReplacer()
        assert replacer.vertex_match_threshold == 0.01
        assert replacer.weight_transfer_method == "nearest"
    
    def test_init_with_config(self):
        """Test replacer initialization with config."""
        config = {
            "vertex_match_threshold": 0.05,
            "weight_transfer_method": "barycentric"
        }
        replacer = ModelReplacer(config)
        assert replacer.vertex_match_threshold == 0.05
        assert replacer.weight_transfer_method == "barycentric"
    
    def test_analyze_compatibility_identical(self):
        """Test compatibility analysis with identical meshes."""
        replacer = ModelReplacer()
        
        mesh = Mesh(
            name="test",
            vertices=[
                Vertex(position=(0, 0, 0)),
                Vertex(position=(1, 0, 0)),
                Vertex(position=(0, 1, 0))
            ],
            triangles=[
                Triangle(indices=(0, 1, 2))
            ]
        )
        
        analysis = replacer.analyze_compatibility(mesh, mesh)
        
        assert analysis["compatible"] == True
        assert analysis["score"] == 1.0
        assert len(analysis["issues"]) == 0
    
    def test_analyze_compatibility_different_size(self):
        """Test compatibility analysis with different sized meshes."""
        replacer = ModelReplacer()
        
        small_mesh = Mesh(
            name="small",
            vertices=[
                Vertex(position=(0, 0, 0)),
                Vertex(position=(1, 0, 0)),
                Vertex(position=(0, 1, 0))
            ],
            triangles=[Triangle(indices=(0, 1, 2))]
        )
        
        large_mesh = Mesh(
            name="large",
            vertices=[
                Vertex(position=(i, 0, 0))
                for i in range(100)
            ],
            triangles=[
                Triangle(indices=(i, i+1, i+2))
                for i in range(98)
            ]
        )
        
        analysis = replacer.analyze_compatibility(small_mesh, large_mesh)
        
        assert len(analysis["issues"]) > 0
        assert analysis["score"] < 1.0
    
    def test_vertex_properties(self):
        """Test Vertex class properties."""
        vertex = Vertex(
            position=(1.0, 2.0, 3.0),
            normal=(0.0, 0.0, 1.0),
            bone_weights={0: 0.5, 1: 0.3, 2: 0.2}
        )
        
        pos = vertex.position_array
        assert pos[0] == 1.0
        assert pos[1] == 2.0
        assert pos[2] == 3.0
    
    def test_vertex_normalize_weights(self):
        """Test bone weight normalization."""
        vertex = Vertex(
            position=(0, 0, 0),
            bone_weights={0: 2.0, 1: 3.0, 2: 5.0}
        )
        
        vertex.normalize_bone_weights()
        
        total = sum(vertex.bone_weights.values())
        assert abs(total - 1.0) < 0.001
    
    def test_mesh_properties(self):
        """Test Mesh class properties."""
        mesh = Mesh(
            name="test",
            vertices=[
                Vertex(position=(0, 0, 0)),
                Vertex(position=(1, 2, 3)),
                Vertex(position=(-1, -2, -3))
            ],
            triangles=[
                Triangle(indices=(0, 1, 2))
            ]
        )
        
        assert mesh.vertex_count == 3
        assert mesh.triangle_count == 1
        
        bounds_min = mesh.bounds_min
        assert bounds_min[0] == -1
        assert bounds_min[1] == -2
        assert bounds_min[2] == -3
        
        bounds_max = mesh.bounds_max
        assert bounds_max[0] == 1
        assert bounds_max[1] == 2
        assert bounds_max[2] == 3
    
    def test_skeleton_operations(self):
        """Test Skeleton class operations."""
        skeleton = Skeleton(
            name="test",
            bones=[
                Bone(name="root", parent_index=-1),
                Bone(name="spine", parent_index=0),
                Bone(name="head", parent_index=1)
            ]
        )
        
        assert skeleton.get_bone_index("root") == 0
        assert skeleton.get_bone_index("spine") == 1
        assert skeleton.get_bone_index("head") == 2
        assert skeleton.get_bone_index("nonexistent") == -1
        
        chain = skeleton.get_bone_chain(2)
        assert chain == [0, 1, 2]


# ============================================================
#  Skeleton Retarget Tests
# ============================================================

class TestSkeletonRetarget:
    """Tests for SkeletonRetarget class."""
    
    def test_init(self):
        """Test retarget initialization."""
        retarget = SkeletonRetarget()
        assert retarget.similarity_threshold == 0.6
        assert retarget.preserve_ik == True
    
    def test_retarget_by_name(self):
        """Test retargeting by name matching."""
        retarget = SkeletonRetarget()
        
        from core.skeleton_retarget import Skeleton as SkelSkeleton, Bone as SkelBone
        
        source = SkelSkeleton(
            name="source",
            bones=[
                SkelBone(name="root", parent_index=-1),
                SkelBone(name="spine_01", parent_index=0),
                SkelBone(name="spine_02", parent_index=1),
                SkelBone(name="head", parent_index=2)
            ]
        )
        
        target = SkelSkeleton(
            name="target",
            bones=[
                SkelBone(name="root", parent_index=-1),
                SkelBone(name="spine_01", parent_index=0),
                SkelBone(name="head", parent_index=1)
            ]
        )
        
        result = retarget.retarget(source, target, BoneMappingStrategy.NAME_MATCH)
        
        assert result.success == True
        assert len(result.bone_mappings) > 0
    
    def test_retarget_by_hierarchy(self):
        """Test retargeting by hierarchy matching."""
        retarget = SkeletonRetarget()
        
        from core.skeleton_retarget import Skeleton as SkelSkeleton, Bone as SkelBone
        
        source = SkelSkeleton(
            name="source",
            bones=[
                SkelBone(name="pelvis", parent_index=-1),
                SkelBone(name="spine", parent_index=0),
                SkelBone(name="neck", parent_index=1),
                SkelBone(name="head", parent_index=2)
            ]
        )
        
        target = SkelSkeleton(
            name="target",
            bones=[
                SkelBone(name="hips", parent_index=-1),
                SkelBone(name="spine", parent_index=0),
                SkelBone(name="neck", parent_index=1),
                SkelBone(name="head", parent_index=2)
            ]
        )
        
        result = retarget.retarget(source, target, BoneMappingStrategy.HIERARCHY)
        
        assert result.success == True
    
    def test_names_similar(self):
        """Test name similarity check."""
        retarget = SkeletonRetarget()
        
        assert retarget._names_similar("spine_01", "spine_02") == True
        assert retarget._names_similar("upperarm_l", "upperarm_r") == True
        assert retarget._names_similar("head", "foot") == False


# ============================================================
#  Asset Manager Tests
# ============================================================

class TestAssetManager:
    """Tests for AssetManager class."""
    
    def test_init(self, tmp_path):
        """Test manager initialization."""
        manager = AssetManager(str(tmp_path))
        
        assert manager.base_dir == tmp_path
        assert manager.cache_dir == tmp_path / ".cache"
    
    def test_scan_assets(self, tmp_path):
        """Test asset scanning."""
        # Create test files
        (tmp_path / "mesh.fbx").write_bytes(b"fake fbx")
        (tmp_path / "texture.png").write_bytes(b"fake png")
        (tmp_path / "config.json").write_text("{}")
        
        manager = AssetManager(str(tmp_path))
        assets = manager.scan_assets()
        
        assert len(assets) == 3
    
    def test_get_asset(self, tmp_path):
        """Test getting asset metadata."""
        (tmp_path / "test.fbx").write_bytes(b"fake fbx")
        
        manager = AssetManager(str(tmp_path))
        manager.scan_assets()
        
        asset = manager.get_asset("test.fbx")
        assert asset is not None
        assert asset.filename == "test.fbx"
        assert asset.asset_type == AssetType.MESH
    
    def test_get_assets_by_type(self, tmp_path):
        """Test getting assets by type."""
        (tmp_path / "mesh1.fbx").write_bytes(b"fake")
        (tmp_path / "mesh2.fbx").write_bytes(b"fake")
        (tmp_path / "texture.png").write_bytes(b"fake")
        
        manager = AssetManager(str(tmp_path))
        manager.scan_assets()
        
        mesh_assets = manager.get_assets_by_type(AssetType.MESH)
        assert len(mesh_assets) == 2
        
        texture_assets = manager.get_assets_by_type(AssetType.TEXTURE)
        assert len(texture_assets) == 1
    
    def test_add_tag(self, tmp_path):
        """Test adding tags to assets."""
        (tmp_path / "test.fbx").write_bytes(b"fake")
        
        manager = AssetManager(str(tmp_path))
        manager.scan_assets()
        
        manager.add_tag("test.fbx", "character")
        manager.add_tag("test.fbx", "cody")
        
        asset = manager.get_asset("test.fbx")
        assert "character" in asset.tags
        assert "cody" in asset.tags
    
    def test_create_version(self, tmp_path):
        """Test creating asset versions."""
        test_file = tmp_path / "test.fbx"
        test_file.write_bytes(b"version 1")
        
        manager = AssetManager(str(tmp_path))
        manager.scan_assets()
        
        version = manager.create_version("test.fbx", "Initial version")
        
        assert version.version == "v1"
        assert version.changes == "Initial version"
        
        # Modify file
        test_file.write_bytes(b"version 2")
        
        version2 = manager.create_version("test.fbx", "Updated")
        assert version2.version == "v2"
        
        # Check versions
        versions = manager.get_versions("test.fbx")
        assert len(versions) == 2
    
    def test_get_statistics(self, tmp_path):
        """Test getting asset statistics."""
        (tmp_path / "mesh.fbx").write_bytes(b"fake")
        (tmp_path / "texture.png").write_bytes(b"fake")
        
        manager = AssetManager(str(tmp_path))
        manager.scan_assets()
        
        stats = manager.get_statistics()
        
        assert stats["total_assets"] == 2
        assert "mesh" in stats["by_type"]
        assert "texture" in stats["by_type"]


# ============================================================
#  Vertex Matcher Tests
# ============================================================

class TestVertexMatcher:
    """Tests for VertexMatcher class."""
    
    def test_init(self):
        """Test matcher initialization."""
        matcher = VertexMatcher()
        assert matcher.max_distance == 0.1
        assert matcher.position_weight == 0.5
    
    def test_match_nearest_identical(self):
        """Test matching identical point clouds."""
        matcher = VertexMatcher()
        
        positions = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0]
        ], dtype=np.float32)
        
        result = matcher.match_nearest(positions, positions)
        
        assert result.match_rate == 1.0
        assert len(result.matches) == 4
        assert result.average_distance == 0.0
    
    def test_match_nearest_offset(self):
        """Test matching offset point clouds."""
        matcher = VertexMatcher()
        
        source = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0]
        ], dtype=np.float32)
        
        target = np.array([
            [0.01, 0, 0],
            [1.01, 0, 0],
            [0.01, 1, 0]
        ], dtype=np.float32)
        
        result = matcher.match_nearest(source, target, max_distance=0.1)
        
        assert result.match_rate == 1.0
    
    def test_match_nearest_partial(self):
        """Test partial matching."""
        matcher = VertexMatcher()
        
        source = np.array([
            [0, 0, 0],
            [1, 0, 0]
        ], dtype=np.float32)
        
        target = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0]
        ], dtype=np.float32)
        
        result = matcher.match_nearest(source, target)
        
        assert result.match_rate == 1.0
        assert len(result.unmatched_target) == 1
    
    def test_match_with_normals(self):
        """Test matching with normal weighting."""
        matcher = VertexMatcher()
        
        positions = np.array([
            [0, 0, 0],
            [1, 0, 0]
        ], dtype=np.float32)
        
        normals = np.array([
            [0, 0, 1],
            [0, 0, 1]
        ], dtype=np.float32)
        
        result = matcher.match_with_normals(positions, normals, positions, normals)
        
        assert result.match_rate == 1.0
    
    def test_normalize_positions(self):
        """Test position normalization."""
        matcher = VertexMatcher()
        
        positions = np.array([
            [10, 20, 30],
            [40, 50, 60]
        ], dtype=np.float32)
        
        normalized = matcher._normalize_positions(positions)
        
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0
    
    def test_cluster_vertices(self):
        """Test vertex clustering."""
        matcher = VertexMatcher()
        
        positions = np.array([
            [0, 0, 0],
            [0.01, 0, 0],
            [0.02, 0, 0],
            [1, 1, 1],
            [1.01, 1, 1]
        ], dtype=np.float32)
        
        clusters = matcher._cluster_vertices(positions, region_size=0.1)
        
        assert len(clusters) == 2  # Two clusters


# ============================================================
#  Integration Tests
# ============================================================

class TestIntegration:
    """Integration tests for multiple modules."""
    
    def test_pak_parser_asset_manager(self, tmp_path):
        """Test PAK parser with asset manager."""
        # Create mock PAK file
        pak_file = tmp_path / "test.pak"
        
        # Create asset manager
        manager = AssetManager(str(tmp_path / "assets"))
        
        # Create test assets
        (tmp_path / "assets" / "mesh.fbx").write_bytes(b"fake")
        (tmp_path / "assets" / "texture.png").write_bytes(b"fake")
        
        manager.scan_assets()
        
        assert len(manager._assets) == 2
    
    def test_model_replacer_vertex_matcher(self):
        """Test model replacer with vertex matcher."""
        replacer = ModelReplacer()
        
        # Create test meshes
        source = Mesh(
            name="source",
            vertices=[
                Vertex(position=(0, 0, 0)),
                Vertex(position=(1, 0, 0)),
                Vertex(position=(0, 1, 0))
            ],
            triangles=[Triangle(indices=(0, 1, 2))]
        )
        
        target = Mesh(
            name="target",
            vertices=[
                Vertex(position=(0, 0, 0)),
                Vertex(position=(1, 0, 0)),
                Vertex(position=(0, 1, 0))
            ],
            triangles=[Triangle(indices=(0, 1, 2))]
        )
        
        # Analyze compatibility
        analysis = replacer.analyze_compatibility(source, target)
        
        assert analysis["compatible"] == True


# ============================================================
#  Fixtures
# ============================================================

@pytest.fixture
def sample_mesh():
    """Create a sample mesh for testing."""
    return Mesh(
        name="sample",
        vertices=[
            Vertex(position=(0, 0, 0)),
            Vertex(position=(1, 0, 0)),
            Vertex(position=(0, 1, 0)),
            Vertex(position=(1, 1, 0))
        ],
        triangles=[
            Triangle(indices=(0, 1, 2)),
            Triangle(indices=(1, 3, 2))
        ]
    )


@pytest.fixture
def sample_skeleton():
    """Create a sample skeleton for testing."""
    return Skeleton(
        name="sample",
        bones=[
            Bone(name="root", parent_index=-1),
            Bone(name="spine", parent_index=0),
            Bone(name="head", parent_index=1),
            Bone(name="arm_l", parent_index=1),
            Bone(name="arm_r", parent_index=1)
        ]
    )


@pytest.fixture
def vertex_matcher():
    """Create a vertex matcher for testing."""
    return VertexMatcher()


# ============================================================
#  Main
# ============================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
