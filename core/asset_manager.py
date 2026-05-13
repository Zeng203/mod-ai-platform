"""
Asset Manager

Manages game assets for the Mod AI Platform, including:
- Asset discovery and scanning
- Metadata tracking
- Version management
- Cache management
"""

import os
import json
import hashlib
import shutil
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Any
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)

class AssetType(Enum):
    """Types of game assets."""
    MESH = "mesh"
    SKELETON = "skeleton"
    ANIMATION = "animation"
    TEXTURE = "texture"
    MATERIAL = "material"
    SOUND = "sound"
    BLUEPRINT = "blueprint"
    UNKNOWN = "unknown"

@dataclass
class AssetMetadata:
    """Metadata for a game asset."""
    filepath: str
    filename: str
    asset_type: AssetType
    size_bytes: int
    hash_md5: str
    game: str
    character: Optional[str] = None
    created_at: str = ""
    modified_at: str = ""
    tags: List[str] = field(default_factory=list)
    properties: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        data = asdict(self)
        data['asset_type'] = self.asset_type.value
        return data
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'AssetMetadata':
        """Create from dictionary."""
        data['asset_type'] = AssetType(data['asset_type'])
        return cls(**data)

@dataclass
class AssetVersion:
    """Version information for an asset."""
    version: str
    hash_md5: str
    created_at: str
    changes: str
    backup_path: Optional[str] = None

class AssetManager:
    """
    Manages game assets for the Mod AI Platform.
    
    Provides functionality to:
    - Scan and discover game assets
    - Track asset metadata
    - Manage asset versions
    - Cache frequently used assets
    
    Usage:
        manager = AssetManager("path/to/assets")
        assets = manager.scan_assets()
        manager.export_metadata("assets.json")
    """
    
    def __init__(self, base_dir: str, cache_dir: Optional[str] = None):
        """
        Initialize the asset manager.
        
        Args:
            base_dir: Base directory for assets
            cache_dir: Optional cache directory
        """
        self.base_dir = Path(base_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else self.base_dir / ".cache"
        self.metadata_file = self.base_dir / "assets_metadata.json"
        
        self._assets: Dict[str, AssetMetadata] = {}
        self._versions: Dict[str, List[AssetVersion]] = {}
        
        # Create directories
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Load existing metadata
        self._load_metadata()
        
        logger.info(f"AssetManager initialized: {self.base_dir}")
    
    def scan_assets(self, pattern: str = "**/*") -> List[AssetMetadata]:
        """
        Scan for assets in the base directory.
        
        Args:
            pattern: Glob pattern to match files
            
        Returns:
            List of discovered asset metadata
        """
        logger.info(f"Scanning assets: {self.base_dir}")
        
        discovered = []
        
        for filepath in self.base_dir.glob(pattern):
            if filepath.is_file() and not filepath.name.startswith('.'):
                # Skip cache and metadata files
                if '.cache' in str(filepath) or filepath.name == 'assets_metadata.json':
                    continue
                
                metadata = self._create_metadata(filepath)
                self._assets[metadata.filepath] = metadata
                discovered.append(metadata)
        
        # Save metadata
        self._save_metadata()
        
        logger.info(f"Discovered {len(discovered)} assets")
        return discovered
    
    def get_asset(self, filepath: str) -> Optional[AssetMetadata]:
        """
        Get metadata for a specific asset.
        
        Args:
            filepath: Path to the asset (relative to base_dir)
            
        Returns:
            AssetMetadata or None if not found
        """
        return self._assets.get(filepath)
    
    def get_assets_by_type(self, asset_type: AssetType) -> List[AssetMetadata]:
        """
        Get all assets of a specific type.
        
        Args:
            asset_type: Type of assets to retrieve
            
        Returns:
            List of matching assets
        """
        return [a for a in self._assets.values() if a.asset_type == asset_type]
    
    def get_assets_by_character(self, character: str) -> List[AssetMetadata]:
        """
        Get all assets for a specific character.
        
        Args:
            character: Character name
            
        Returns:
            List of matching assets
        """
        return [a for a in self._assets.values() 
                if a.character and a.character.lower() == character.lower()]
    
    def add_tag(self, filepath: str, tag: str):
        """Add a tag to an asset."""
        if filepath in self._assets:
            if tag not in self._assets[filepath].tags:
                self._assets[filepath].tags.append(tag)
                self._save_metadata()
    
    def remove_tag(self, filepath: str, tag: str):
        """Remove a tag from an asset."""
        if filepath in self._assets:
            if tag in self._assets[filepath].tags:
                self._assets[filepath].tags.remove(tag)
                self._save_metadata()
    
    def create_version(self, filepath: str, changes: str) -> AssetVersion:
        """
        Create a new version of an asset.
        
        Args:
            filepath: Path to the asset
            changes: Description of changes
            
        Returns:
            New AssetVersion
        """
        if filepath not in self._assets:
            raise KeyError(f"Asset not found: {filepath}")
        
        metadata = self._assets[filepath]
        
        # Create backup
        backup_dir = self.cache_dir / "versions" / metadata.filename
        backup_dir.mkdir(parents=True, exist_ok=True)
        
        version_num = len(self._versions.get(filepath, [])) + 1
        backup_path = backup_dir / f"v{version_num}_{metadata.filename}"
        
        source_path = self.base_dir / filepath
        shutil.copy2(source_path, backup_path)
        
        # Create version record
        version = AssetVersion(
            version=f"v{version_num}",
            hash_md5=metadata.hash_md5,
            created_at=datetime.now().isoformat(),
            changes=changes,
            backup_path=str(backup_path)
        )
        
        if filepath not in self._versions:
            self._versions[filepath] = []
        self._versions[filepath].append(version)
        
        logger.info(f"Created version {version_num} for {filepath}")
        return version
    
    def get_versions(self, filepath: str) -> List[AssetVersion]:
        """Get version history for an asset."""
        return self._versions.get(filepath, [])
    
    def restore_version(self, filepath: str, version: str):
        """
        Restore an asset to a specific version.
        
        Args:
            filepath: Path to the asset
            version: Version to restore (e.g., "v1")
        """
        versions = self._versions.get(filepath, [])
        
        for v in versions:
            if v.version == version and v.backup_path:
                source = Path(v.backup_path)
                target = self.base_dir / filepath
                
                if source.exists():
                    shutil.copy2(source, target)
                    
                    # Update metadata
                    self._assets[filepath] = self._create_metadata(target)
                    self._save_metadata()
                    
                    logger.info(f"Restored {filepath} to {version}")
                    return
        
        raise ValueError(f"Version {version} not found for {filepath}")
    
    def export_metadata(self, output_path: str):
        """
        Export asset metadata to JSON.
        
        Args:
            output_path: Path to output JSON file
        """
        data = {
            "exported_at": datetime.now().isoformat(),
            "base_dir": str(self.base_dir),
            "asset_count": len(self._assets),
            "assets": {k: v.to_dict() for k, v in self._assets.items()}
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Exported metadata to {output_path}")
    
    def import_metadata(self, input_path: str):
        """
        Import asset metadata from JSON.
        
        Args:
            input_path: Path to input JSON file
        """
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for filepath, metadata_dict in data.get('assets', {}).items():
            self._assets[filepath] = AssetMetadata.from_dict(metadata_dict)
        
        self._save_metadata()
        logger.info(f"Imported {len(data.get('assets', {}))} asset metadata entries")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get asset statistics."""
        stats = {
            "total_assets": len(self._assets),
            "by_type": {},
            "by_game": {},
            "total_size_mb": 0.0
        }
        
        for asset in self._assets.values():
            # Count by type
            type_name = asset.asset_type.value
            stats["by_type"][type_name] = stats["by_type"].get(type_name, 0) + 1
            
            # Count by game
            stats["by_game"][asset.game] = stats["by_game"].get(asset.game, 0) + 1
            
            # Sum size
            stats["total_size_mb"] += asset.size_bytes / (1024 * 1024)
        
        return stats
    
    def _create_metadata(self, filepath: Path) -> AssetMetadata:
        """Create metadata for a file."""
        stat = filepath.stat()
        
        # Calculate MD5 hash
        md5_hash = hashlib.md5()
        with open(filepath, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                md5_hash.update(chunk)
        
        # Determine asset type
        asset_type = self._detect_asset_type(filepath)
        
        # Try to detect character name
        character = self._detect_character(filepath)
        
        # Detect game
        game = self._detect_game(filepath)
        
        return AssetMetadata(
            filepath=str(filepath.relative_to(self.base_dir)),
            filename=filepath.name,
            asset_type=asset_type,
            size_bytes=stat.st_size,
            hash_md5=md5_hash.hexdigest(),
            game=game,
            character=character,
            created_at=datetime.fromtimestamp(stat.st_ctime).isoformat(),
            modified_at=datetime.fromtimestamp(stat.st_mtime).isoformat()
        )
    
    def _detect_asset_type(self, filepath: Path) -> AssetType:
        """Detect asset type from file extension."""
        suffix = filepath.suffix.lower()
        
        type_map = {
            '.fbx': AssetType.MESH,
            '.obj': AssetType.MESH,
            '.glb': AssetType.MESH,
            '.gltf': AssetType.MESH,
            '.uasset': AssetType.MESH,
            '.png': AssetType.TEXTURE,
            '.jpg': AssetType.TEXTURE,
            '.tga': AssetType.TEXTURE,
            '.dds': AssetType.TEXTURE,
            '.mat': AssetType.MATERIAL,
            '.wav': AssetType.SOUND,
            '.mp3': AssetType.SOUND,
            '.uasset': AssetType.BLUEPRINT,
        }
        
        # Check filename patterns
        name_lower = filepath.stem.lower()
        if '_skeleton' in name_lower or '_skel' in name_lower:
            return AssetType.SKELETON
        if '_anim' in name_lower:
            return AssetType.ANIMATION
        
        return type_map.get(suffix, AssetType.UNKNOWN)
    
    def _detect_character(self, filepath: Path) -> Optional[str]:
        """Try to detect character name from filepath."""
        path_str = str(filepath).lower()
        
        # Common character names
        characters = [
            'cody', 'may', 'miki', 'rose', 'violet',
            'dr_hakim', 'elephant', 'squirrel'
        ]
        
        for char in characters:
            if char in path_str:
                return char.capitalize()
        
        return None
    
    def _detect_game(self, filepath: Path) -> str:
        """Try to detect game name from filepath."""
        path_str = str(filepath).lower()
        
        if 'it-takes-two' in path_str or 'ittakestwo' in path_str:
            return "It Takes Two"
        if 'unreal' in path_str or 'ue4' in path_str:
            return "Unreal Engine"
        
        return "Unknown"
    
    def _load_metadata(self):
        """Load metadata from file."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                for filepath, metadata_dict in data.get('assets', {}).items():
                    self._assets[filepath] = AssetMetadata.from_dict(metadata_dict)
                
                logger.info(f"Loaded {len(self._assets)} asset metadata entries")
            except Exception as e:
                logger.error(f"Failed to load metadata: {e}")
    
    def _save_metadata(self):
        """Save metadata to file."""
        data = {
            "saved_at": datetime.now().isoformat(),
            "base_dir": str(self.base_dir),
            "assets": {k: v.to_dict() for k, v in self._assets.items()}
        }
        
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
