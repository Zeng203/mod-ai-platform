"""
Mod AI Platform - API Server

FastAPI backend providing REST API for:
- Mod processing
- Agent management
- Status monitoring
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Mod AI Platform API",
    description="AI Multi-Agent Game Mod Development Platform",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
#  Models
# ============================================================

class ModAnalysisRequest(BaseModel):
    """Request model for mod analysis."""
    mod_path: str
    game: str = "Unknown"
    options: Dict[str, Any] = {}

class ModAnalysisResponse(BaseModel):
    """Response model for mod analysis."""
    success: bool
    mod_name: str
    vertex_count: int
    triangle_count: int
    bone_count: int
    compatibility_score: float
    issues: List[str]
    recommendations: List[str]

class AgentStatus(BaseModel):
    """Agent status model."""
    role: str
    busy: bool
    current_task: Optional[str]
    completed_tasks: int
    failed_tasks: int

class WorkflowRequest(BaseModel):
    """Request model for workflow execution."""
    workflow_name: str
    params: Dict[str, Any]

class WorkflowResponse(BaseModel):
    """Response model for workflow execution."""
    success: bool
    tasks: List[Dict[str, Any]]
    total_time: float
    output_files: List[str]
    warnings: List[str]
    errors: List[str]

class QualityCheckRequest(BaseModel):
    """Request model for quality check."""
    mod_path: str
    game: str = "Unknown"

class QualityCheckResponse(BaseModel):
    """Response model for quality check."""
    mod_name: str
    total_files: int
    valid_files: int
    issues: List[Dict[str, Any]]
    performance_score: float
    compatibility_score: float
    overall_score: float
    recommendations: List[str]

# ============================================================
#  Global State
# ============================================================

# Import agents (lazy initialization)
agents_initialized = False
coordinator = None
model_matcher = None
skeleton_adapter = None
quality_checker = None
mimo_client = None

def initialize_agents():
    """Initialize AI agents."""
    global agents_initialized, coordinator, model_matcher, skeleton_adapter, quality_checker, mimo_client
    
    if agents_initialized:
        return
    
    try:
        from agents import AgentCoordinator, ModelMatcherAgent, SkeletonAdapterAgent, QualityCheckerAgent
        from agents.mimo_client import MiMoClient, MiMoConfig
        
        # Initialize MiMo client if API key is available
        api_key = os.getenv("MIMO_API_KEY")
        if api_key:
            config = MiMoConfig(api_key=api_key)
            mimo_client = MiMoClient(config)
        
        # Initialize agents
        coordinator = AgentCoordinator()
        model_matcher = ModelMatcherAgent(mimo_client)
        skeleton_adapter = SkeletonAdapterAgent(mimo_client)
        quality_checker = QualityCheckerAgent(mimo_client)
        
        # Register agents with coordinator
        from agents.coordinator import AgentRole
        coordinator.register_agent(AgentRole.MODEL_MATCHER, model_matcher)
        coordinator.register_agent(AgentRole.SKELETON_ADAPTER, skeleton_adapter)
        coordinator.register_agent(AgentRole.QUALITY_CHECKER, quality_checker)
        
        agents_initialized = True
        logger.info("Agents initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize agents: {e}")

# ============================================================
#  Routes - Health
# ============================================================

@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Mod AI Platform API",
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# ============================================================
#  Routes - Mod Analysis
# ============================================================

@app.post("/api/mod/analyze", response_model=ModAnalysisResponse)
async def analyze_mod(request: ModAnalysisRequest):
    """
    Analyze a mod file.
    
    Returns detailed information about the mod including:
    - Vertex and triangle counts
    - Bone information
    - Compatibility score
    - Issues and recommendations
    """
    initialize_agents()
    
    try:
        # Use model matcher agent
        analysis = model_matcher.analyze_model(request.mod_path)
        
        return ModAnalysisResponse(
            success=True,
            mod_name=analysis.model_name,
            vertex_count=analysis.vertex_count,
            triangle_count=analysis.triangle_count,
            bone_count=analysis.bone_count,
            compatibility_score=1.0,  # TODO: Calculate actual score
            issues=analysis.issues,
            recommendations=analysis.recommendations
        )
        
    except Exception as e:
        logger.error(f"Mod analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/mod/match")
async def match_models(source: str, target: str):
    """
    Analyze compatibility between two models.
    
    Returns compatibility analysis including:
    - Vertex match rate
    - Bone match rate
    - Size ratio
    - Overall compatibility score
    """
    initialize_agents()
    
    try:
        result = model_matcher.match_models(source, target)
        
        return {
            "success": True,
            "compatible": result.compatible,
            "score": result.score,
            "vertex_match_rate": result.vertex_match_rate,
            "bone_match_rate": result.bone_match_rate,
            "size_ratio": result.size_ratio,
            "issues": result.issues,
            "recommendations": result.recommendations
        }
        
    except Exception as e:
        logger.error(f"Model matching failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================
#  Routes - Skeleton
# ============================================================

@app.post("/api/skeleton/analyze")
async def analyze_skeleton(skeleton_data: Dict[str, Any]):
    """
    Analyze a skeleton structure.
    
    Returns skeleton analysis including:
    - Bone count
    - Naming convention
    - IK detection
    - Bone chains
    """
    initialize_agents()
    
    try:
        analysis = skeleton_adapter.analyze_skeleton(skeleton_data)
        
        return {
            "success": True,
            "skeleton_name": analysis.skeleton_name,
            "bone_count": analysis.bone_count,
            "root_bones": analysis.root_bones,
            "naming_convention": analysis.naming_convention,
            "has_ik": analysis.has_ik,
            "chains": analysis.chains,
            "issues": analysis.issues
        }
        
    except Exception as e:
        logger.error(f"Skeleton analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/skeleton/retarget")
async def retarget_skeleton(source: Dict[str, Any], target: Dict[str, Any]):
    """
    Analyze skeleton retargeting.
    
    Returns retargeting analysis including:
    - Bone mappings
    - Unmapped bones
    - Confidence score
    - Recommendations
    """
    initialize_agents()
    
    try:
        result = skeleton_adapter.retarget(source, target)
        
        return {
            "success": True,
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
        
    except Exception as e:
        logger.error(f"Skeleton retargeting failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================
#  Routes - Quality Check
# ============================================================

@app.post("/api/quality/check", response_model=QualityCheckResponse)
async def check_quality(request: QualityCheckRequest):
    """
    Perform quality check on a mod.
    
    Returns quality report including:
    - File statistics
    - Issues found
    - Performance score
    - Recommendations
    """
    initialize_agents()
    
    try:
        report = quality_checker.check_mod(request.mod_path, request.game)
        
        return QualityCheckResponse(
            mod_name=report.mod_name,
            total_files=report.total_files,
            valid_files=report.valid_files,
            issues=[
                {
                    "severity": i.severity.value,
                    "category": i.category,
                    "message": i.message,
                    "file": i.file_path
                }
                for i in report.issues
            ],
            performance_score=report.performance_score,
            compatibility_score=report.compatibility_score,
            overall_score=report.overall_score,
            recommendations=report.recommendations
        )
        
    except Exception as e:
        logger.error(f"Quality check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================
#  Routes - Workflow
# ============================================================

@app.post("/api/workflow/run", response_model=WorkflowResponse)
async def run_workflow(request: WorkflowRequest, background_tasks: BackgroundTasks):
    """
    Run a complete workflow.
    
    Executes a series of tasks using multiple agents.
    """
    initialize_agents()
    
    try:
        import asyncio
        
        result = await coordinator.run_workflow(
            request.params,
            request.workflow_name
        )
        
        return WorkflowResponse(
            success=result.success,
            tasks=[
                {
                    "id": t.id,
                    "name": t.name,
                    "status": t.status.value,
                    "agent": t.agent_role.value
                }
                for t in result.tasks
            ],
            total_time=result.total_time,
            output_files=result.output_files,
            warnings=result.warnings,
            errors=result.errors
        )
        
    except Exception as e:
        logger.error(f"Workflow execution failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/workflow/status")
async def get_workflow_status():
    """Get status of all agents and tasks."""
    initialize_agents()
    
    return {
        "agents": coordinator.get_agent_status() if coordinator else {},
        "tasks": coordinator.get_task_status() if coordinator else []
    }

# ============================================================
#  Routes - Status
# ============================================================

@app.get("/api/status")
async def get_status():
    """Get platform status."""
    # Read Hermes status
    hermes_home = os.getenv("HERMES_HOME", os.path.expanduser("~/.hermes"))
    gateway_state_path = os.path.join(hermes_home, "gateway_state.json")
    live_status_path = os.path.join(hermes_home, "live_status.json")
    
    gateway_state = None
    live_status = None
    
    try:
        if os.path.exists(gateway_state_path):
            with open(gateway_state_path, 'r') as f:
                gateway_state = json.load(f)
    except Exception:
        pass
    
    try:
        if os.path.exists(live_status_path):
            with open(live_status_path, 'r') as f:
                live_status = json.load(f)
    except Exception:
        pass
    
    return {
        "timestamp": datetime.now().isoformat(),
        "agents_initialized": agents_initialized,
        "gateway_state": gateway_state,
        "live_status": live_status
    }

# ============================================================
#  Routes - Upload
# ============================================================

@app.post("/api/upload/mod")
async def upload_mod(file: UploadFile = File(...)):
    """
    Upload a mod file for analysis.
    """
    try:
        # Create upload directory
        upload_dir = Path("uploads")
        upload_dir.mkdir(exist_ok=True)
        
        # Save file
        file_path = upload_dir / file.filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        return {
            "success": True,
            "filename": file.filename,
            "path": str(file_path),
            "size": len(content)
        }
        
    except Exception as e:
        logger.error(f"File upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================
#  Routes - Games
# ============================================================

@app.get("/api/games")
async def list_games():
    """List available games."""
    return {
        "games": [
            {
                "id": "arrow-slide",
                "name": "箭头方块消消乐",
                "description": "考验你的反应速度",
                "icon": "🎯"
            },
            {
                "id": "tea-merge",
                "name": "奶茶合成",
                "description": "合成各种奶茶",
                "icon": "🧋"
            }
        ]
    }

# ============================================================
#  Startup
# ============================================================

@app.on_event("startup")
async def startup_event():
    """Initialize on startup."""
    logger.info("Mod AI Platform API starting...")
    initialize_agents()
    logger.info("Mod AI Platform API ready")

# ============================================================
#  Main
# ============================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
