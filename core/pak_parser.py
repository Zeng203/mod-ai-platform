"""
UE4 PAK File Parser

Supports parsing PAK files from Unreal Engine 4 (v7-v11).
Handles directory index reading, file extraction, and compression.

Based on reverse engineering of UE4 PAK format:
- v7: Legacy format used in older UE4 games
- v8-v9: Intermediate formats
- v10-v11: Modern formats with improved compression
"""

import struct
import zlib
import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, BinaryIO
from dataclasses import dataclass, field
from enum import IntEnum
from io import BytesIO

logger = logging.getLogger(__name__)

# PAK Magic Numbers
PAK_MAGIC = 0x5A6F12E1
PAK_MAGIC_BAK = 0x5A6F12E2

class PAKVersion(IntEnum):
    """Supported PAK file versions."""
    V7 = 7
    V8 = 8
    V9 = 9
    V10 = 10
    V11 = 11

class CompressionMethod(IntEnum):
    """Compression methods used in PAK files."""
    NONE = 0
    ZLIB = 1
    GZIP = 2
    LZ4 = 4
    OODLE = 6

@dataclass
class PAKEntry:
    """Represents a single file entry in a PAK archive."""
    filename: str
    offset: int
    size: int
    compressed_size: int
    flags: int
    compression_method: CompressionMethod
    hash: bytes = b""
    blocks: List[Tuple[int, int]] = field(default_factory=list)
    compression_block_size: int = 0
    
    @property
    def is_compressed(self) -> bool:
        """Check if this entry is compressed."""
        return self.compression_method != CompressionMethod.NONE
    
    @property
    def size_mb(self) -> float:
        """Get file size in megabytes."""
        return self.size / (1024 * 1024)

@dataclass
class PAKHeader:
    """PAK file header information."""
    magic: int
    version: PAKVersion
    index_offset: int
    index_size: int
    index_hash: bytes
    frozen: bool = False

@dataclass
class PAKInfo:
    """Summary information about a PAK file."""
    filepath: str
    version: PAKVersion
    entry_count: int
    total_size: int
    index_offset: int
    is_encrypted: bool
    mount_point: str = ""

class PAKParser:
    """
    Parser for Unreal Engine 4 PAK files.
    
    Supports reading PAK files from version 7 to 11, including:
    - Directory index parsing
    - File extraction (compressed and uncompressed)
    - Hash verification
    - Mount point detection
    
    Usage:
        parser = PAKParser()
        info = parser.read_info("game.pak")
        parser.extract_file("game.pak", "Engine/Content/Characters/Mesh.uasset", "output/")
    """
    
    def __init__(self, encryption_key: Optional[bytes] = None):
        """
        Initialize the PAK parser.
        
        Args:
            encryption_key: Optional AES-256 key for encrypted PAK files
        """
        self.encryption_key = encryption_key
        self._entry_cache: Dict[str, Dict[str, PAKEntry]] = {}
        logger.info("PAKParser initialized")
    
    def read_info(self, filepath: str) -> PAKInfo:
        """
        Read summary information from a PAK file.
        
        Args:
            filepath: Path to the PAK file
            
        Returns:
            PAKInfo object with file summary
            
        Raises:
            FileNotFoundError: If PAK file doesn't exist
            ValueError: If PAK file is invalid or corrupted
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"PAK file not found: {filepath}")
        
        logger.info(f"Reading PAK info: {filepath}")
        
        with open(filepath, 'rb') as f:
            # Read header
            header = self._read_header(f)
            
            # Read index to get entry count
            entries = self._read_index(f, header)
            
            # Check for encryption
            is_encrypted = self._check_encryption(entries)
            
            # Get mount point
            mount_point = self._get_mount_point(entries)
            
            info = PAKInfo(
                filepath=str(filepath),
                version=header.version,
                entry_count=len(entries),
                total_size=filepath.stat().st_size,
                index_offset=header.index_offset,
                is_encrypted=is_encrypted,
                mount_point=mount_point
            )
            
            logger.info(f"PAK v{header.version}: {len(entries)} entries, "
                       f"{info.total_size / (1024*1024):.1f} MB")
            
            return info
    
    def list_files(self, filepath: str, pattern: str = "*") -> List[str]:
        """
        List all files in a PAK archive.
        
        Args:
            filepath: Path to the PAK file
            pattern: Optional glob pattern to filter files
            
        Returns:
            List of filenames matching the pattern
        """
        entries = self._get_entries(filepath)
        files = list(entries.keys())
        
        if pattern != "*":
            from fnmatch import fnmatch
            files = [f for f in files if fnmatch(f.lower(), pattern.lower())]
        
        logger.info(f"Found {len(files)} files matching '{pattern}'")
        return sorted(files)
    
    def extract_file(self, filepath: str, entry_name: str, 
                     output_dir: str) -> Path:
        """
        Extract a single file from a PAK archive.
        
        Args:
            filepath: Path to the PAK file
            entry_name: Name of the file to extract
            output_dir: Directory to extract to
            
        Returns:
            Path to the extracted file
            
        Raises:
            KeyError: If entry_name not found in archive
            ValueError: If extraction fails
        """
        entries = self._get_entries(filepath)
        
        if entry_name not in entries:
            raise KeyError(f"File not found in PAK: {entry_name}")
        
        entry = entries[entry_name]
        output_path = Path(output_dir) / entry_name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Extracting: {entry_name} ({entry.size_mb:.2f} MB)")
        
        with open(filepath, 'rb') as f:
            # Seek to file data
            f.seek(entry.offset)
            
            # Read compressed data
            if entry.is_compressed:
                compressed_data = f.read(entry.compressed_size)
                data = self._decompress(compressed_data, entry.compression_method)
            else:
                data = f.read(entry.size)
            
            # Verify hash if available
            if entry.hash:
                actual_hash = hashlib.sha256(data).digest()
                if actual_hash != entry.hash:
                    logger.warning(f"Hash mismatch for {entry_name}")
            
            # Write to output
            with open(output_path, 'wb') as out:
                out.write(data)
        
        logger.info(f"Extracted to: {output_path}")
        return output_path
    
    def extract_all(self, filepath: str, output_dir: str,
                    pattern: str = "*") -> List[Path]:
        """
        Extract all files from a PAK archive.
        
        Args:
            filepath: Path to the PAK file
            output_dir: Directory to extract to
            pattern: Optional glob pattern to filter files
            
        Returns:
            List of paths to extracted files
        """
        files = self.list_files(filepath, pattern)
        extracted = []
        
        for filename in files:
            try:
                path = self.extract_file(filepath, filename, output_dir)
                extracted.append(path)
            except Exception as e:
                logger.error(f"Failed to extract {filename}: {e}")
        
        logger.info(f"Extracted {len(extracted)}/{len(files)} files")
        return extracted
    
    def find_character_files(self, filepath: str, 
                            character_name: str) -> Dict[str, List[str]]:
        """
        Find files related to a specific character.
        
        Args:
            filepath: Path to the PAK file
            character_name: Name of the character to search for
            
        Returns:
            Dictionary with categories of found files
        """
        all_files = self.list_files(filepath)
        char_lower = character_name.lower()
        
        result = {
            "meshes": [],
            "skeletons": [],
            "animations": [],
            "textures": [],
            "materials": [],
            "other": []
        }
        
        for f in all_files:
            if char_lower not in f.lower():
                continue
            
            f_lower = f.lower()
            if "_mesh" in f_lower or ".fbx" in f_lower:
                result["meshes"].append(f)
            elif "_skeleton" in f_lower or "_skel" in f_lower:
                result["skeletons"].append(f)
            elif "_anim" in f_lower:
                result["animations"].append(f)
            elif "_tex" in f_lower or ".png" in f_lower:
                result["textures"].append(f)
            elif "_mat" in f_lower:
                result["materials"].append(f)
            else:
                result["other"].append(f)
        
        total = sum(len(v) for v in result.values())
        logger.info(f"Found {total} files for character '{character_name}'")
        
        return result
    
    def _read_header(self, f: BinaryIO) -> PAKHeader:
        """Read and parse PAK file header."""
        # Try reading from end of file (most PAK versions store header there)
        f.seek(-96, 2)  # 96 bytes from end
        data = f.read(96)
        
        # Try to find magic number
        magic = struct.unpack_from('<I', data, 88)[0]
        
        if magic == PAK_MAGIC or magic == PAK_MAGIC_BAK:
            # Header is at the end
            version = PAKVersion(struct.unpack_from('<I', data, 84)[0])
            index_offset = struct.unpack_from('<Q', data, 72)[0]
            index_size = struct.unpack_from('<Q', data, 64)[0]
            index_hash = data[0:32]
            frozen = magic == PAK_MAGIC_BAK
            
            return PAKHeader(
                magic=magic,
                version=version,
                index_offset=index_offset,
                index_size=index_size,
                index_hash=index_hash,
                frozen=frozen
            )
        
        # Try reading from beginning (some older formats)
        f.seek(0)
        data = f.read(44)
        magic = struct.unpack_from('<I', data, 0)[0]
        
        if magic == PAK_MAGIC:
            version = PAKVersion(struct.unpack_from('<I', data, 4)[0])
            index_offset = struct.unpack_from('<Q', data, 8)[0]
            index_size = struct.unpack_from('<Q', data, 16)[0]
            index_hash = data[24:56]
            
            return PAKHeader(
                magic=magic,
                version=version,
                index_offset=index_offset,
                index_size=index_size,
                index_hash=index_hash
            )
        
        raise ValueError("Invalid PAK file: magic number not found")
    
    def _read_index(self, f: BinaryIO, header: PAKHeader) -> Dict[str, PAKEntry]:
        """Read the PAK directory index."""
        f.seek(header.index_offset)
        
        if header.version >= PAKVersion.V10:
            return self._read_index_v10(f, header)
        elif header.version >= PAKVersion.V8:
            return self._read_index_v8(f, header)
        else:
            return self._read_index_v7(f, header)
    
    def _read_index_v7(self, f: BinaryIO, header: PAKHeader) -> Dict[str, PAKEntry]:
        """Read index for PAK v7 format."""
        entries = {}
        
        # Read entry count
        entry_count = struct.unpack('<I', f.read(4))[0]
        
        for _ in range(entry_count):
            # Read filename
            name_len = struct.unpack('<I', f.read(4))[0]
            filename = f.read(name_len).decode('utf-8', errors='replace')
            
            # Read entry data
            offset = struct.unpack('<Q', f.read(8))[0]
            size = struct.unpack('<Q', f.read(8))[0]
            compressed_size = struct.unpack('<Q', f.read(8))[0]
            flags = struct.unpack('<I', f.read(4))[0]
            compression = CompressionMethod(struct.unpack('<I', f.read(4))[0])
            
            # Read hash
            hash_data = f.read(20)  # SHA1 hash
            
            entry = PAKEntry(
                filename=filename,
                offset=offset,
                size=size,
                compressed_size=compressed_size,
                flags=flags,
                compression_method=compression,
                hash=hash_data
            )
            
            entries[filename] = entry
        
        return entries
    
    def _read_index_v8(self, f: BinaryIO, header: PAKHeader) -> Dict[str, PAKEntry]:
        """Read index for PAK v8-v9 format."""
        entries = {}
        
        # Read entry count
        entry_count = struct.unpack('<I', f.read(4))[0]
        
        for _ in range(entry_count):
            # Read filename (UTF-16 in v8+)
            name_len = struct.unpack('<I', f.read(4))[0]
            filename = f.read(name_len * 2).decode('utf-16-le', errors='replace')
            filename = filename.rstrip('\x00')
            
            # Read entry data
            offset = struct.unpack('<Q', f.read(8))[0]
            size = struct.unpack('<Q', f.read(8))[0]
            compressed_size = struct.unpack('<Q', f.read(8))[0]
            flags = struct.unpack('<I', f.read(4))[0]
            compression = CompressionMethod(struct.unpack('<I', f.read(4))[0])
            
            # Read hash (SHA-256 in v8+)
            hash_data = f.read(32)
            
            # Read compression blocks if compressed
            blocks = []
            block_size = 0
            if compression != CompressionMethod.NONE:
                block_count = struct.unpack('<I', f.read(4))[0]
                for _ in range(block_count):
                    block_offset = struct.unpack('<Q', f.read(8))[0]
                    block_size_data = struct.unpack('<Q', f.read(8))[0]
                    blocks.append((block_offset, block_size_data))
                block_size = struct.unpack('<I', f.read(4))[0]
            
            entry = PAKEntry(
                filename=filename,
                offset=offset,
                size=size,
                compressed_size=compressed_size,
                flags=flags,
                compression_method=compression,
                hash=hash_data,
                blocks=blocks,
                compression_block_size=block_size
            )
            
            entries[filename] = entry
        
        return entries
    
    def _read_index_v10(self, f: BinaryIO, header: PAKHeader) -> Dict[str, PAKEntry]:
        """Read index for PAK v10-v11 format."""
        entries = {}
        
        # Read primary index
        entry_count = struct.unpack('<I', f.read(4))[0]
        
        # Read path hash index
        path_hash_seed = struct.unpack('<Q', f.read(8))[0]
        
        # Read directory index
        dir_count = struct.unpack('<I', f.read(4))[0]
        directories = {}
        
        for _ in range(dir_count):
            dir_name_len = struct.unpack('<I', f.read(4))[0]
            dir_name = f.read(dir_name_len).decode('utf-8', errors='replace')
            
            file_count = struct.unpack('<I', f.read(4))[0]
            files = []
            
            for _ in range(file_count):
                file_name_len = struct.unpack('<I', f.read(4))[0]
                file_name = f.read(file_name_len).decode('utf-8', errors='replace')
                file_hash = struct.unpack('<I', f.read(4))[0]
                files.append((file_name, file_hash))
            
            directories[dir_name] = files
        
        # Read entries
        for _ in range(entry_count):
            # Read filename
            name_len = struct.unpack('<I', f.read(4))[0]
            filename = f.read(name_len).decode('utf-8', errors='replace')
            
            # Read entry data
            offset = struct.unpack('<Q', f.read(8))[0]
            size = struct.unpack('<Q', f.read(8))[0]
            compressed_size = struct.unpack('<Q', f.read(8))[0]
            flags = struct.unpack('<I', f.read(4))[0]
            compression = CompressionMethod(struct.unpack('<I', f.read(4))[0])
            
            # Read hash
            hash_data = f.read(32)
            
            # Read compression blocks if compressed
            blocks = []
            block_size = 0
            if compression != CompressionMethod.NONE:
                block_count = struct.unpack('<I', f.read(4))[0]
                for _ in range(block_count):
                    block_offset = struct.unpack('<Q', f.read(8))[0]
                    block_size_data = struct.unpack('<Q', f.read(8))[0]
                    blocks.append((block_offset, block_size_data))
                block_size = struct.unpack('<I', f.read(4))[0]
            
            entry = PAKEntry(
                filename=filename,
                offset=offset,
                size=size,
                compressed_size=compressed_size,
                flags=flags,
                compression_method=compression,
                hash=hash_data,
                blocks=blocks,
                compression_block_size=block_size
            )
            
            entries[filename] = entry
        
        return entries
    
    def _decompress(self, data: bytes, method: CompressionMethod) -> bytes:
        """Decompress data using the specified method."""
        if method == CompressionMethod.ZLIB:
            return zlib.decompress(data)
        elif method == CompressionMethod.GZIP:
            return zlib.decompress(data, 16 + zlib.MAX_WBITS)
        elif method == CompressionMethod.LZ4:
            return self._decompress_lz4(data)
        elif method == CompressionMethod.OODLE:
            return self._decompress_oodle(data)
        else:
            raise ValueError(f"Unsupported compression method: {method}")
    
    def _decompress_lz4(self, data: bytes) -> bytes:
        """Decompress LZ4 compressed data."""
        try:
            import lz4.frame
            return lz4.frame.decompress(data)
        except ImportError:
            raise ImportError("lz4 library required for LZ4 decompression")
    
    def _decompress_oodle(self, data: bytes) -> bytes:
        """Decompress Oodle compressed data."""
        try:
            import oodle
            return oodle.decompress(data)
        except ImportError:
            raise ImportError("oodle library required for Oodle decompression")
    
    def _get_entries(self, filepath: str) -> Dict[str, PAKEntry]:
        """Get cached entries for a PAK file."""
        if filepath not in self._entry_cache:
            with open(filepath, 'rb') as f:
                header = self._read_header(f)
                self._entry_cache[filepath] = self._read_index(f, header)
        return self._entry_cache[filepath]
    
    def _check_encryption(self, entries: Dict[str, PAKEntry]) -> bool:
        """Check if any entries are encrypted."""
        for entry in entries.values():
            if entry.flags & 0x01:  # Encrypted flag
                return True
        return False
    
    def _get_mount_point(self, entries: Dict[str, PAKEntry]) -> str:
        """Extract mount point from entry paths."""
        if not entries:
            return ""
        
        # Find common prefix
        first_path = next(iter(entries.keys()))
        parts = first_path.split('/')
        
        mount_point = ""
        for part in parts[:-1]:  # Exclude filename
            mount_point += part + "/"
            # Check if all entries start with this prefix
            if all(e.startswith(mount_point) for e in entries.keys()):
                continue
            else:
                mount_point = mount_point.rsplit('/', 2)[0] + "/"
                break
        
        return mount_point.rstrip('/')
