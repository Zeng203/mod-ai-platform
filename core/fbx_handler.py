"""
FBX/GLB File Handler

Handles loading, processing, and exporting of 3D model files.
Supports FBX and GLB/GLTF formats.
"""

import struct
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, BinaryIO
from dataclasses import dataclass, field
import numpy as np

logger = logging.getLogger(__name__)

@dataclass
class MeshData:
    """Raw mesh data from file."""
    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    indices: np.ndarray
    bone_weights: Optional[np.ndarray] = None
    bone_indices: Optional[np.ndarray] = None

@dataclass
class SkeletonData:
    """Raw skeleton data from file."""
    bone_names: List[str]
    parent_indices: List[int]
    bind_matrices: np.ndarray
    inverse_bind_matrices: np.ndarray

@dataclass
class AnimationData:
    """Raw animation data from file."""
    name: str
    duration: float
    fps: float
    channels: Dict[str, Dict[str, np.ndarray]]

class FBXHandler:
    """
    Handler for FBX files.
    
    Provides functionality to:
    - Read FBX files and extract mesh/skeleton data
    - Write FBX files with modified data
    - Convert between formats
    
    Note: Requires FBX SDK for full functionality.
    Falls back to basic parsing when SDK is not available.
    """
    
    def __init__(self):
        """Initialize the FBX handler."""
        self._fbx_available = False
        
        try:
            import fbx
            import FbxCommon
            self._fbx_available = True
            logger.info("FBX SDK available")
        except ImportError:
            logger.warning("FBX SDK not available, using fallback parser")
    
    def read(self, filepath: str) -> Dict[str, Any]:
        """
        Read an FBX file and extract data.
        
        Args:
            filepath: Path to the FBX file
            
        Returns:
            Dictionary with mesh, skeleton, and animation data
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"FBX file not found: {filepath}")
        
        logger.info(f"Reading FBX: {filepath}")
        
        if self._fbx_available:
            return self._read_with_sdk(filepath)
        else:
            return self._read_fallback(filepath)
    
    def write(self, filepath: str, data: Dict[str, Any]):
        """
        Write data to an FBX file.
        
        Args:
            filepath: Output path
            data: Dictionary with mesh, skeleton, and animation data
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Writing FBX: {filepath}")
        
        if self._fbx_available:
            self._write_with_sdk(filepath, data)
        else:
            self._write_fallback(filepath, data)
    
    def _read_with_sdk(self, filepath: Path) -> Dict[str, Any]:
        """Read FBX using FBX SDK."""
        import fbx
        import FbxCommon
        
        sdk_manager, scene = FbxCommon.InitializeSdkObjects()
        result = FbxCommon.LoadScene(sdk_manager, scene, str(filepath))
        
        if not result:
            raise ValueError(f"Failed to load FBX: {filepath}")
        
        data = {
            "meshes": [],
            "skeletons": [],
            "animations": []
        }
        
        # Extract meshes
        root_node = scene.GetRootNode()
        self._extract_meshes_recursive(root_node, data)
        
        # Extract animations
        for i in range(scene.GetSrcObjectCount()):
            obj = scene.GetSrcObject(i)
            if isinstance(obj, fbx.FbxAnimStack):
                anim_data = self._extract_animation(obj)
                if anim_data:
                    data["animations"].append(anim_data)
        
        sdk_manager.Destroy()
        
        return data
    
    def _extract_meshes_recursive(self, node, data: Dict):
        """Recursively extract meshes from FBX node."""
        import fbx
        
        if node.GetNodeAttribute():
            attr_type = node.GetNodeAttribute().GetAttributeType()
            
            if attr_type == fbx.FbxNodeAttribute.eMesh:
                mesh = node.GetMesh()
                mesh_data = self._extract_mesh_data(mesh)
                if mesh_data:
                    data["meshes"].append(mesh_data)
            
            elif attr_type == fbx.FbxNodeAttribute.eSkeleton:
                skeleton_data = self._extract_skeleton_data(node)
                if skeleton_data:
                    data["skeletons"].append(skeleton_data)
        
        # Recurse children
        for i in range(node.GetChildCount()):
            self._extract_meshes_recursive(node.GetChild(i), data)
    
    def _extract_mesh_data(self, mesh) -> Optional[MeshData]:
        """Extract mesh data from FBX mesh."""
        import fbx
        
        control_points = mesh.GetControlPoints()
        vertex_count = mesh.GetControlPointsCount()
        
        if vertex_count == 0:
            return None
        
        # Extract positions
        positions = np.zeros((vertex_count, 3), dtype=np.float32)
        for i in range(vertex_count):
            pos = control_points[i]
            positions[i] = [pos[0], pos[1], pos[2]]
        
        # Extract normals
        normals = np.zeros((vertex_count, 3), dtype=np.float32)
        normal_layer = mesh.GetLayer(0, fbx.FbxLayerElement.eNormal)
        if normal_layer:
            normal_array = normal_layer.GetDirectArray()
            for i in range(normal_array.GetCount()):
                normal = normal_array.GetAt(i)
                normals[i] = [normal[0], normal[1], normal[2]]
        
        # Extract UVs
        uvs = np.zeros((vertex_count, 2), dtype=np.float32)
        uv_layer = mesh.GetLayer(0, fbx.FbxLayerElement.eUV)
        if uv_layer:
            uv_array = uv_layer.GetDirectArray()
            for i in range(uv_array.GetCount()):
                uv = uv_array.GetAt(i)
                uvs[i] = [uv[0], uv[1]]
        
        # Extract indices
        polygon_count = mesh.GetPolygonCount()
        indices = np.zeros(polygon_count * 3, dtype=np.int32)
        
        for i in range(polygon_count):
            for j in range(3):
                indices[i * 3 + j] = mesh.GetPolygonVertex(i, j)
        
        return MeshData(
            positions=positions,
            normals=normals,
            uvs=uvs,
            indices=indices
        )
    
    def _extract_skeleton_data(self, node) -> Optional[SkeletonData]:
        """Extract skeleton data from FBX node."""
        import fbx
        
        bone_names = []
        parent_indices = []
        
        def traverse_bone(bone_node, parent_idx):
            bone_names.append(bone_node.GetName())
            parent_indices.append(parent_idx)
            
            current_idx = len(bone_names) - 1
            
            for i in range(bone_node.GetChildCount()):
                traverse_bone(bone_node.GetChild(i), current_idx)
        
        traverse_bone(node, -1)
        
        if not bone_names:
            return None
        
        # Create bind matrices (simplified)
        bone_count = len(bone_names)
        bind_matrices = np.eye(4, dtype=np.float32)
        bind_matrices = np.tile(bind_matrices, (bone_count, 1, 1))
        
        return SkeletonData(
            bone_names=bone_names,
            parent_indices=parent_indices,
            bind_matrices=bind_matrices,
            inverse_bind_matrices=np.linalg.inv(bind_matrices)
        )
    
    def _extract_animation(self, anim_stack) -> Optional[AnimationData]:
        """Extract animation data from FBX animation stack."""
        # Simplified animation extraction
        return AnimationData(
            name=anim_stack.GetName(),
            duration=0.0,
            fps=30.0,
            channels={}
        )
    
    def _read_fallback(self, filepath: Path) -> Dict[str, Any]:
        """Fallback FBX reader without SDK."""
        logger.info("Using fallback FBX reader")
        
        with open(filepath, 'rb') as f:
            # Read FBX header
            header = f.read(23)
            
            if not header.startswith(b'Kaydara FBX Binary'):
                # Try ASCII format
                f.seek(0)
                return self._read_fbx_ascii(f)
            
            # Binary format
            return self._read_fbx_binary(f)
    
    def _read_fbx_ascii(self, f) -> Dict[str, Any]:
        """Read ASCII FBX file."""
        content = f.read().decode('utf-8', errors='replace')
        
        # Simple vertex extraction
        vertices = []
        for line in content.split('\n'):
            if 'Vertices:' in line:
                # Extract vertex data
                pass
        
        return {
            "meshes": [],
            "skeletons": [],
            "animations": []
        }
    
    def _read_fbx_binary(self, f) -> Dict[str, Any]:
        """Read binary FBX file."""
        return {
            "meshes": [],
            "skeletons": [],
            "animations": []
        }
    
    def _write_with_sdk(self, filepath: Path, data: Dict[str, Any]):
        """Write FBX using SDK."""
        import fbx
        import FbxCommon
        
        sdk_manager, scene = FbxCommon.InitializeSdkObjects()
        
        # Create mesh
        if "meshes" in data and data["meshes"]:
            mesh_data = data["meshes"][0]
            self._create_fbx_mesh(sdk_manager, scene, mesh_data)
        
        # Save
        FbxCommon.SaveScene(sdk_manager, scene, str(filepath))
        sdk_manager.Destroy()
    
    def _create_fbx_mesh(self, sdk_manager, scene, mesh_data: MeshData):
        """Create FBX mesh from data."""
        import fbx
        
        mesh = fbx.FbxMesh.Create(sdk_manager, "mesh")
        
        # Set control points
        mesh.InitControlPoints(len(mesh_data.positions))
        for i, pos in enumerate(mesh_data.positions):
            mesh.SetControlPointAt(fbx.FbxVector4(pos[0], pos[1], pos[2]), i)
        
        # Set polygons
        for i in range(0, len(mesh_data.indices), 3):
            mesh.BeginPolygon()
            mesh.AddPolygon(int(mesh_data.indices[i]))
            mesh.AddPolygon(int(mesh_data.indices[i + 1]))
            mesh.AddPolygon(int(mesh_data.indices[i + 2]))
            mesh.EndPolygon()
        
        # Add to scene
        node = fbx.FbxNode.Create(sdk_manager, "mesh_node")
        node.SetNodeAttribute(mesh)
        scene.GetRootNode().AddChild(node)
    
    def _write_fallback(self, filepath: Path, data: Dict[str, Any]):
        """Fallback FBX writer."""
        logger.info("Using fallback FBX writer")
        
        # Write as OBJ instead
        obj_path = filepath.with_suffix('.obj')
        
        with open(obj_path, 'w') as f:
            f.write("# Mod AI Platform - FBX Export\n")
            
            if "meshes" in data and data["meshes"]:
                mesh_data = data["meshes"][0]
                
                # Write vertices
                for pos in mesh_data.positions:
                    f.write(f"v {pos[0]} {pos[1]} {pos[2]}\n")
                
                # Write faces
                for i in range(0, len(mesh_data.indices), 3):
                    f.write(f"f {mesh_data.indices[i]+1} {mesh_data.indices[i+1]+1} {mesh_data.indices[i+2]+1}\n")
        
        logger.info(f"Wrote OBJ to: {obj_path}")


class GLBHandler:
    """
    Handler for GLB/GLTF files.
    
    Provides functionality to:
    - Read GLB/GLTF files
    - Write GLB/GLTF files
    - Convert between formats
    """
    
    def __init__(self):
        """Initialize the GLB handler."""
        self._gltflib_available = False
        
        try:
            import pygltflib
            self._gltflib_available = True
            logger.info("pygltflib available")
        except ImportError:
            logger.warning("pygltflib not available, using fallback parser")
    
    def read(self, filepath: str) -> Dict[str, Any]:
        """
        Read a GLB/GLTF file.
        
        Args:
            filepath: Path to the file
            
        Returns:
            Dictionary with mesh, skeleton, and animation data
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"GLB file not found: {filepath}")
        
        logger.info(f"Reading GLB: {filepath}")
        
        if self._gltflib_available:
            return self._read_with_lib(filepath)
        else:
            return self._read_fallback(filepath)
    
    def write(self, filepath: str, data: Dict[str, Any]):
        """
        Write data to a GLB file.
        
        Args:
            filepath: Output path
            data: Dictionary with mesh, skeleton, and animation data
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Writing GLB: {filepath}")
        
        if self._gltflib_available:
            self._write_with_lib(filepath, data)
        else:
            self._write_fallback(filepath, data)
    
    def _read_with_lib(self, filepath: Path) -> Dict[str, Any]:
        """Read GLB using pygltflib."""
        import pygltflib
        
        gltf = pygltflib.GLTF2().load(str(filepath))
        
        data = {
            "meshes": [],
            "skeletons": [],
            "animations": []
        }
        
        # Extract meshes
        for mesh in gltf.meshes:
            for primitive in mesh.primitives:
                mesh_data = self._extract_primitive(gltf, primitive)
                if mesh_data:
                    data["meshes"].append(mesh_data)
        
        # Extract skeletons
        for skin in gltf.skins:
            skeleton_data = self._extract_skin(gltf, skin)
            if skeleton_data:
                data["skeletons"].append(skeleton_data)
        
        # Extract animations
        for anim in gltf.animations:
            anim_data = self._extract_animation(gltf, anim)
            if anim_data:
                data["animations"].append(anim_data)
        
        return data
    
    def _extract_primitive(self, gltf, primitive) -> Optional[MeshData]:
        """Extract mesh data from GLTF primitive."""
        # Get accessor for positions
        if primitive.attributes.POSITION is None:
            return None
        
        pos_accessor = gltf.accessors[primitive.attributes.POSITION]
        positions = self._read_accessor(gltf, pos_accessor)
        
        # Get normals
        normals = np.zeros_like(positions)
        if primitive.attributes.NORMAL is not None:
            norm_accessor = gltf.accessors[primitive.attributes.NORMAL]
            normals = self._read_accessor(gltf, norm_accessor)
        
        # Get UVs
        uvs = np.zeros((len(positions), 2), dtype=np.float32)
        if primitive.attributes.TEXCOORD_0 is not None:
            uv_accessor = gltf.accessors[primitive.attributes.TEXCOORD_0]
            uvs = self._read_accessor(gltf, uv_accessor)
        
        # Get indices
        indices = np.array([], dtype=np.int32)
        if primitive.indices is not None:
            idx_accessor = gltf.accessors[primitive.indices]
            indices = self._read_accessor(gltf, idx_accessor).astype(np.int32)
        
        return MeshData(
            positions=positions,
            normals=normals,
            uvs=uvs,
            indices=indices
        )
    
    def _extract_skin(self, gltf, skin) -> Optional[SkeletonData]:
        """Extract skeleton data from GLTF skin."""
        if skin.joints is None:
            return None
        
        bone_names = []
        parent_indices = []
        
        for joint_idx in skin.joints:
            node = gltf.nodes[joint_idx]
            bone_names.append(node.name or f"bone_{joint_idx}")
            
            # Find parent
            parent_idx = -1
            for i, other_idx in enumerate(skin.joints):
                other_node = gltf.nodes[other_idx]
                if other_node.children and joint_idx in other_node.children:
                    parent_idx = i
                    break
            parent_indices.append(parent_idx)
        
        # Get bind matrices
        bind_matrices = np.eye(4, dtype=np.float32)
        if skin.inverseBindMatrices is not None:
            accessor = gltf.accessors[skin.inverseBindMatrices]
            bind_matrices = self._read_accessor(gltf, accessor).reshape(-1, 4, 4)
        
        return SkeletonData(
            bone_names=bone_names,
            parent_indices=parent_indices,
            bind_matrices=np.linalg.inv(bind_matrices) if len(bind_matrices.shape) == 3 else np.eye(4),
            inverse_bind_matrices=bind_matrices if len(bind_matrices.shape) == 3 else np.eye(4)
        )
    
    def _extract_animation(self, gltf, anim) -> Optional[AnimationData]:
        """Extract animation data from GLTF animation."""
        channels = {}
        
        for channel in anim.channels:
            target = channel.target
            node_name = gltf.nodes[target.node].name or f"node_{target.node}"
            
            if node_name not in channels:
                channels[node_name] = {}
            
            sampler = anim.samplers[channel.sampler]
            
            # Read input (time) and output (values)
            input_accessor = gltf.accessors[sampler.input]
            output_accessor = gltf.accessors[sampler.output]
            
            times = self._read_accessor(gltf, input_accessor)
            values = self._read_accessor(gltf, output_accessor)
            
            channels[node_name][target.path] = {
                "times": times,
                "values": values
            }
        
        return AnimationData(
            name=anim.name or "animation",
            duration=0.0,
            fps=30.0,
            channels=channels
        )
    
    def _read_accessor(self, gltf, accessor) -> np.ndarray:
        """Read data from GLTF accessor."""
        buffer_view = gltf.bufferViews[accessor.bufferView]
        buffer = gltf.buffers[buffer_view.buffer]
        
        # Get buffer data
        if hasattr(buffer, 'data'):
            data = buffer.data
        else:
            # Binary data
            data = gltf.binary_blob()
        
        # Calculate offset and size
        byte_offset = (buffer_view.byteOffset or 0) + (accessor.byteOffset or 0)
        
        # Determine component type
        component_sizes = {
            5120: 1,  # BYTE
            5121: 1,  # UNSIGNED_BYTE
            5122: 2,  # SHORT
            5123: 2,  # UNSIGNED_SHORT
            5125: 4,  # UNSIGNED_INT
            5126: 4,  # FLOAT
        }
        
        component_size = component_sizes.get(accessor.componentType, 4)
        
        # Determine number of components
        type_sizes = {
            "SCALAR": 1,
            "VEC2": 2,
            "VEC3": 3,
            "VEC4": 4,
            "MAT2": 4,
            "MAT3": 9,
            "MAT4": 16
        }
        
        num_components = type_sizes.get(accessor.type, 1)
        
        # Read data
        total_size = accessor.count * num_components * component_size
        raw_data = data[byte_offset:byte_offset + total_size]
        
        # Convert to numpy array
        dtype_map = {
            5120: np.int8,
            5121: np.uint8,
            5122: np.int16,
            5123: np.uint16,
            5125: np.uint32,
            5126: np.float32
        }
        
        dtype = dtype_map.get(accessor.componentType, np.float32)
        values = np.frombuffer(raw_data, dtype=dtype)
        
        if num_components > 1:
            values = values.reshape(-1, num_components)
        
        return values.astype(np.float32)
    
    def _write_with_lib(self, filepath: Path, data: Dict[str, Any]):
        """Write GLB using pygltflib."""
        import pygltflib
        
        gltf = pygltflib.GLTF2()
        gltf.asset = pygltflib.Asset(version="2.0")
        
        # Add mesh data
        if "meshes" in data and data["meshes"]:
            mesh_data = data["meshes"][0]
            self._add_mesh_to_gltf(gltf, mesh_data)
        
        # Save
        gltf.save(str(filepath))
    
    def _add_mesh_to_gltf(self, gltf, mesh_data: MeshData):
        """Add mesh data to GLTF."""
        import pygltflib
        
        # Create buffer with vertex data
        # Simplified - real implementation would properly pack data
        
        mesh = pygltflib.Mesh()
        primitive = pygltflib.Primitive()
        primitive.attributes = pygltflib.Attributes()
        
        # Add to gltf
        gltf.meshes.append(mesh)
    
    def _read_fallback(self, filepath: Path) -> Dict[str, Any]:
        """Fallback GLB reader."""
        logger.info("Using fallback GLB reader")
        
        with open(filepath, 'rb') as f:
            # Read GLB header
            magic = f.read(4)
            if magic != b'glTF':
                raise ValueError("Invalid GLB file")
            
            version = struct.unpack('<I', f.read(4))[0]
            length = struct.unpack('<I', f.read(4))[0]
            
            logger.info(f"GLB version: {version}, length: {length}")
        
        return {
            "meshes": [],
            "skeletons": [],
            "animations": []
        }
    
    def _write_fallback(self, filepath: Path, data: Dict[str, Any]):
        """Fallback GLB writer."""
        logger.info("Using fallback GLB writer")
        
        # Write minimal GLB
        with open(filepath, 'wb') as f:
            # GLB header
            f.write(b'glTF')
            f.write(struct.pack('<I', 2))  # Version 2
            
            # JSON chunk
            json_data = json.dumps({
                "asset": {"version": "2.0"}
            }).encode('utf-8')
            
            # Pad to 4-byte alignment
            while len(json_data) % 4 != 0:
                json_data += b' '
            
            f.write(struct.pack('<I', len(json_data) + 8))  # Total length
            f.write(struct.pack('<I', len(json_data)))  # Chunk length
            f.write(b'JSON')
            f.write(json_data)
