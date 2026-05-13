"""
Quality Checker Agent

Automated quality checking for game mods:
- File integrity verification
- Format validation
- Compatibility checking
- Performance analysis
"""

import os
import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Set
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)

class Severity(Enum):
    """Severity levels for quality issues."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"

@dataclass
class QualityIssue:
    """Represents a quality issue found during checking."""
    severity: Severity
    category: str
    message: str
    file_path: Optional[str] = None
    line_number: Optional[int] = None
    suggestion: Optional[str] = None

@dataclass
class FileCheck:
    """Result of checking a single file."""
    file_path: str
    file_type: str
    size_bytes: int
    hash_md5: str
    valid: bool
    issues: List[QualityIssue] = field(default_factory=list)

@dataclass
class QualityReport:
    """Complete quality check report."""
    mod_name: str
    game: str
    total_files: int
    checked_files: int
    valid_files: int
    issues: List[QualityIssue]
    file_checks: List[FileCheck]
    performance_score: float
    compatibility_score: float
    overall_score: float
    recommendations: List[str]
    ai_analysis: Optional[str] = None

class QualityCheckerAgent:
    """
    Agent for automated quality checking.
    
    Performs comprehensive quality checks on game mods:
    - File format validation
    - Dependency checking
    - Performance analysis
    - Compatibility verification
    
    Usage:
        checker = QualityCheckerAgent(mimo_client)
        report = checker.check_mod("path/to/mod")
        print(report.overall_score)
    """
    
    # Supported file types and their validators
    FILE_TYPES = {
        ".fbx": "mesh",
        ".obj": "mesh",
        ".glb": "mesh",
        ".gltf": "mesh",
        ".uasset": "unreal_asset",
        ".png": "texture",
        ".jpg": "texture",
        ".tga": "texture",
        ".dds": "texture",
        ".mat": "material",
        ".wav": "audio",
        ".mp3": "audio",
        ".json": "data",
        ".xml": "data",
        ".ini": "config",
        ".txt": "text"
    }
    
    # Performance thresholds
    THRESHOLDS = {
        "max_texture_size_mb": 50,
        "max_mesh_size_mb": 100,
        "max_total_size_mb": 5000,
        "max_vertices": 500000,
        "max_triangles": 1000000,
        "max_bones": 200
    }
    
    def __init__(self, mimo_client=None, config: Optional[Dict] = None):
        """
        Initialize the quality checker agent.
        
        Args:
            mimo_client: MiMo API client instance
            config: Optional configuration
        """
        self.mimo_client = mimo_client
        self.config = config or {}
        
        # Update thresholds from config
        if "thresholds" in self.config:
            self.THRESHOLDS.update(self.config["thresholds"])
        
        logger.info("QualityCheckerAgent initialized")
    
    def check_mod(self, mod_path: str, game: str = "Unknown") -> QualityReport:
        """
        Perform comprehensive quality check on a mod.
        
        Args:
            mod_path: Path to the mod directory
            game: Target game name
            
        Returns:
            QualityReport with check results
        """
        mod_path = Path(mod_path)
        logger.info(f"Checking mod: {mod_path}")
        
        if not mod_path.exists():
            return self._create_error_report(
                str(mod_path), game, "Mod path does not exist"
            )
        
        # Collect all files
        files = list(mod_path.rglob("*"))
        files = [f for f in files if f.is_file() and not f.name.startswith('.')]
        
        # Check each file
        file_checks = []
        issues = []
        
        for filepath in files:
            check = self._check_file(filepath, mod_path)
            file_checks.append(check)
            issues.extend(check.issues)
        
        # Perform mod-level checks
        issues.extend(self._check_mod_structure(mod_path, files))
        issues.extend(self._check_dependencies(mod_path, files))
        issues.extend(self._check_performance(file_checks))
        
        # Calculate scores
        valid_files = sum(1 for c in file_checks if c.valid)
        performance_score = self._calculate_performance_score(file_checks)
        compatibility_score = self._calculate_compatibility_score(file_checks)
        overall_score = (performance_score + compatibility_score) / 2
        
        # Generate recommendations
        recommendations = self._generate_recommendations(issues, file_checks)
        
        # Get AI analysis if available
        ai_analysis = None
        if self.mimo_client:
            ai_analysis = self._get_ai_analysis(mod_path, files, issues)
        
        report = QualityReport(
            mod_name=mod_path.name,
            game=game,
            total_files=len(files),
            checked_files=len(file_checks),
            valid_files=valid_files,
            issues=issues,
            file_checks=file_checks,
            performance_score=performance_score,
            compatibility_score=compatibility_score,
            overall_score=overall_score,
            recommendations=recommendations,
            ai_analysis=ai_analysis
        )
        
        logger.info(f"Quality check complete: {len(issues)} issues, "
                   f"score={overall_score:.2f}")
        
        return report
    
    def check_file(self, filepath: str) -> FileCheck:
        """
        Check a single file.
        
        Args:
            filepath: Path to the file
            
        Returns:
            FileCheck result
        """
        return self._check_file(Path(filepath), Path(filepath).parent)
    
    def process_check(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process check task from coordinator."""
        mod_path = data.get("mod_path")
        game = data.get("game", "Unknown")
        
        if not mod_path:
            raise ValueError("mod_path is required")
        
        report = self.check_mod(mod_path, game)
        
        return {
            "mod_name": report.mod_name,
            "total_files": report.total_files,
            "valid_files": report.valid_files,
            "issues": [
                {
                    "severity": i.severity.value,
                    "category": i.category,
                    "message": i.message,
                    "file": i.file_path
                }
                for i in report.issues
            ],
            "performance_score": report.performance_score,
            "compatibility_score": report.compatibility_score,
            "overall_score": report.overall_score,
            "recommendations": report.recommendations
        }
    
    def process_full_check(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process full check task from coordinator."""
        return self.process_check(data)
    
    def process_validate_mapping(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process mapping validation task."""
        mapping = data.get("mapping", {})
        
        issues = []
        
        # Check for empty mappings
        if not mapping:
            issues.append({
                "severity": "error",
                "category": "mapping",
                "message": "Empty bone mapping"
            })
        
        # Check for duplicate targets
        targets = [m.get("target") for m in mapping.values() if isinstance(m, dict)]
        if len(targets) != len(set(targets)):
            issues.append({
                "severity": "warning",
                "category": "mapping",
                "message": "Duplicate target bones in mapping"
            })
        
        return {
            "valid": len(issues) == 0,
            "issues": issues
        }
    
    def _check_file(self, filepath: Path, base_path: Path) -> FileCheck:
        """Check a single file."""
        relative_path = filepath.relative_to(base_path)
        suffix = filepath.suffix.lower()
        file_type = self.FILE_TYPES.get(suffix, "unknown")
        
        # Get file info
        stat = filepath.stat()
        size_bytes = stat.st_size
        
        # Calculate hash
        md5_hash = hashlib.md5()
        with open(filepath, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                md5_hash.update(chunk)
        
        # Check for issues
        issues = []
        valid = True
        
        # Check file size
        if size_bytes == 0:
            issues.append(QualityIssue(
                severity=Severity.WARNING,
                category="file",
                message=f"Empty file: {relative_path}",
                file_path=str(relative_path)
            ))
        
        # Check for unsupported types
        if file_type == "unknown":
            issues.append(QualityIssue(
                severity=Severity.INFO,
                category="file",
                message=f"Unknown file type: {suffix}",
                file_path=str(relative_path)
            ))
        
        # Type-specific checks
        if file_type == "texture":
            issues.extend(self._check_texture(filepath, relative_path))
        elif file_type == "mesh":
            issues.extend(self._check_mesh(filepath, relative_path))
        
        if any(i.severity in [Severity.ERROR, Severity.CRITICAL] for i in issues):
            valid = False
        
        return FileCheck(
            file_path=str(relative_path),
            file_type=file_type,
            size_bytes=size_bytes,
            hash_md5=md5_hash.hexdigest(),
            valid=valid,
            issues=issues
        )
    
    def _check_texture(self, filepath: Path,
                       relative_path: Path) -> List[QualityIssue]:
        """Check texture file."""
        issues = []
        
        # Check size
        size_mb = filepath.stat().st_size / (1024 * 1024)
        if size_mb > self.THRESHOLDS["max_texture_size_mb"]:
            issues.append(QualityIssue(
                severity=Severity.WARNING,
                category="performance",
                message=f"Large texture: {size_mb:.1f} MB",
                file_path=str(relative_path),
                suggestion="Consider compressing or reducing resolution"
            ))
        
        return issues
    
    def _check_mesh(self, filepath: Path,
                    relative_path: Path) -> List[QualityIssue]:
        """Check mesh file."""
        issues = []
        
        # Check size
        size_mb = filepath.stat().st_size / (1024 * 1024)
        if size_mb > self.THRESHOLDS["max_mesh_size_mb"]:
            issues.append(QualityIssue(
                severity=Severity.WARNING,
                category="performance",
                message=f"Large mesh: {size_mb:.1f} MB",
                file_path=str(relative_path),
                suggestion="Consider reducing polygon count"
            ))
        
        return issues
    
    def _check_mod_structure(self, mod_path: Path,
                            files: List[Path]) -> List[QualityIssue]:
        """Check mod directory structure."""
        issues = []
        
        # Check for required files
        required_patterns = ["*.json", "*.ini", "*.xml"]
        for pattern in required_patterns:
            if not any(mod_path.rglob(pattern)):
                issues.append(QualityIssue(
                    severity=Severity.INFO,
                    category="structure",
                    message=f"No {pattern} files found",
                    suggestion="Consider adding configuration files"
                ))
        
        # Check for mixed file types
        extensions: Set[str] = set()
        for filepath in files:
            extensions.add(filepath.suffix.lower())
        
        if len(extensions) > 10:
            issues.append(QualityIssue(
                severity=Severity.INFO,
                category="structure",
                message=f"Many file types ({len(extensions)}) - consider organizing"
            ))
        
        return issues
    
    def _check_dependencies(self, mod_path: Path,
                           files: List[Path]) -> List[QualityIssue]:
        """Check for missing dependencies."""
        issues = []
        
        # Check for referenced files
        for filepath in files:
            if filepath.suffix.lower() in ['.json', '.ini', '.xml', '.txt']:
                try:
                    content = filepath.read_text(errors='replace')
                    
                    # Look for file references
                    import re
                    references = re.findall(r'[\w/\\.-]+\.\w+', content)
                    
                    for ref in references:
                        ref_path = mod_path / ref
                        if not ref_path.exists():
                            # Check relative to file
                            ref_path = filepath.parent / ref
                            if not ref_path.exists():
                                issues.append(QualityIssue(
                                    severity=Severity.WARNING,
                                    category="dependency",
                                    message=f"Possible missing file: {ref}",
                                    file_path=str(filepath.relative_to(mod_path))
                                ))
                except Exception:
                    pass
        
        return issues
    
    def _check_performance(self, file_checks: List[FileCheck]) -> List[QualityIssue]:
        """Check for performance issues."""
        issues = []
        
        total_size = sum(c.size_bytes for c in file_checks)
        total_size_mb = total_size / (1024 * 1024)
        
        if total_size_mb > self.THRESHOLDS["max_total_size_mb"]:
            issues.append(QualityIssue(
                severity=Severity.WARNING,
                category="performance",
                message=f"Large mod size: {total_size_mb:.1f} MB",
                suggestion="Consider optimizing assets"
            ))
        
        return issues
    
    def _calculate_performance_score(self, file_checks: List[FileCheck]) -> float:
        """Calculate performance score."""
        if not file_checks:
            return 1.0
        
        score = 1.0
        
        for check in file_checks:
            # Penalize large files
            size_mb = check.size_bytes / (1024 * 1024)
            if size_mb > 100:
                score -= 0.1
            elif size_mb > 50:
                score -= 0.05
        
        return max(score, 0.0)
    
    def _calculate_compatibility_score(self, file_checks: List[FileCheck]) -> float:
        """Calculate compatibility score."""
        if not file_checks:
            return 1.0
        
        valid_count = sum(1 for c in file_checks if c.valid)
        return valid_count / len(file_checks)
    
    def _generate_recommendations(self, issues: List[QualityIssue],
                                  file_checks: List[FileCheck]) -> List[str]:
        """Generate recommendations based on issues."""
        recommendations = []
        
        error_count = sum(1 for i in issues if i.severity == Severity.ERROR)
        warning_count = sum(1 for i in issues if i.severity == Severity.WARNING)
        
        if error_count > 0:
            recommendations.append(
                f"Fix {error_count} error(s) before releasing the mod"
            )
        
        if warning_count > 5:
            recommendations.append(
                f"Review {warning_count} warnings for potential improvements"
            )
        
        # Check for common issues
        categories = {i.category for i in issues}
        
        if "performance" in categories:
            recommendations.append(
                "Consider optimizing assets for better performance"
            )
        
        if "dependency" in categories:
            recommendations.append(
                "Verify all file dependencies are included"
            )
        
        return recommendations
    
    def _get_ai_analysis(self, mod_path: Path, files: List[Path],
                         issues: List[QualityIssue]) -> Optional[str]:
        """Get AI analysis from MiMo."""
        if not self.mimo_client:
            return None
        
        try:
            import asyncio
            
            mod_info = {
                "game": "Unknown",
                "files": [str(f.relative_to(mod_path)) for f in files[:50]],
                "total_size_mb": sum(f.stat().st_size for f in files) / (1024 * 1024)
            }
            
            response = asyncio.get_event_loop().run_until_complete(
                self.mimo_client.check_quality(mod_info)
            )
            
            return response.content
            
        except Exception as e:
            logger.warning(f"Failed to get AI analysis: {e}")
            return None
    
    def _create_error_report(self, mod_path: str, game: str,
                            error_message: str) -> QualityReport:
        """Create an error report."""
        return QualityReport(
            mod_name=Path(mod_path).name,
            game=game,
            total_files=0,
            checked_files=0,
            valid_files=0,
            issues=[QualityIssue(
                severity=Severity.CRITICAL,
                category="system",
                message=error_message
            )],
            file_checks=[],
            performance_score=0.0,
            compatibility_score=0.0,
            overall_score=0.0,
            recommendations=[f"Fix error: {error_message}"]
        )
