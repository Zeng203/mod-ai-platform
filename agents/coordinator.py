"""
Multi-Agent Coordinator

Orchestrates multiple AI agents for game mod development:
- Task decomposition and planning
- Agent dispatching and scheduling
- Result aggregation and validation
- Error handling and recovery
"""

import asyncio
import logging
from typing import Dict, List, Optional, Any, Callable, Awaitable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

logger = logging.getLogger(__name__)

class TaskStatus(Enum):
    """Status of a task."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

class AgentRole(Enum):
    """Roles of agents in the system."""
    COORDINATOR = "coordinator"
    MODEL_MATCHER = "model_matcher"
    SKELETON_ADAPTER = "skeleton_adapter"
    QUALITY_CHECKER = "quality_checker"

@dataclass
class Task:
    """Represents a task to be completed."""
    id: str
    name: str
    description: str
    agent_role: AgentRole
    status: TaskStatus = TaskStatus.PENDING
    input_data: Dict[str, Any] = field(default_factory=dict)
    output_data: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    created_at: str = ""
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error: Optional[str] = None
    priority: int = 0

@dataclass
class AgentState:
    """State of an agent."""
    role: AgentRole
    busy: bool = False
    current_task: Optional[str] = None
    completed_tasks: int = 0
    failed_tasks: int = 0

@dataclass
class WorkflowResult:
    """Result of a complete workflow."""
    success: bool
    tasks: List[Task]
    total_time: float
    output_files: List[str]
    warnings: List[str]
    errors: List[str]

class AgentCoordinator:
    """
    Coordinator for multi-agent collaboration.
    
    Manages task decomposition, agent dispatching, and result aggregation
    for complex game mod development workflows.
    
    Usage:
        coordinator = AgentCoordinator()
        result = await coordinator.run_workflow({
            "source_model": "cody.fbx",
            "target_model": "azusa.glb",
            "output_dir": "output/"
        })
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize the coordinator."""
        self.config = config or {}
        
        # Agent registry
        self._agents: Dict[AgentRole, Any] = {}
        self._agent_states: Dict[AgentRole, AgentState] = {}
        
        # Task management
        self._tasks: Dict[str, Task] = {}
        self._task_queue: asyncio.Queue = asyncio.Queue()
        
        # Workflow templates
        self._workflows: Dict[str, Callable] = {
            "model_replacement": self._workflow_model_replacement,
            "skeleton_retarget": self._workflow_skeleton_retarget,
            "quality_check": self._workflow_quality_check,
        }
        
        # Initialize agent states
        for role in AgentRole:
            self._agent_states[role] = AgentState(role=role)
        
        logger.info("AgentCoordinator initialized")
    
    def register_agent(self, role: AgentRole, agent: Any):
        """Register an agent with the coordinator."""
        self._agents[role] = agent
        logger.info(f"Registered agent: {role.value}")
    
    async def run_workflow(self, params: Dict[str, Any],
                          workflow_name: str = "model_replacement") -> WorkflowResult:
        """
        Run a complete workflow.
        
        Args:
            params: Workflow parameters
            workflow_name: Name of the workflow to run
            
        Returns:
            WorkflowResult with execution details
        """
        start_time = datetime.now()
        
        logger.info(f"Starting workflow: {workflow_name}")
        
        # Get workflow function
        workflow_func = self._workflows.get(workflow_name)
        if not workflow_func:
            raise ValueError(f"Unknown workflow: {workflow_name}")
        
        # Create tasks
        tasks = await workflow_func(params)
        
        # Execute tasks
        results = await self._execute_tasks(tasks)
        
        # Calculate total time
        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()
        
        # Aggregate results
        success = all(t.status == TaskStatus.COMPLETED for t in tasks)
        output_files = []
        warnings = []
        errors = []
        
        for task in tasks:
            if task.output_data.get("output_files"):
                output_files.extend(task.output_data["output_files"])
            if task.output_data.get("warnings"):
                warnings.extend(task.output_data["warnings"])
            if task.error:
                errors.append(f"{task.name}: {task.error}")
        
        result = WorkflowResult(
            success=success,
            tasks=tasks,
            total_time=total_time,
            output_files=output_files,
            warnings=warnings,
            errors=errors
        )
        
        logger.info(f"Workflow complete: success={success}, time={total_time:.1f}s")
        
        return result
    
    async def _execute_tasks(self, tasks: List[Task]) -> List[Task]:
        """Execute a list of tasks with dependency resolution."""
        # Build dependency graph
        task_map = {t.id: t for t in tasks}
        completed: set = set()
        
        # Find tasks with no dependencies
        ready = [t for t in tasks if not t.dependencies]
        
        while ready:
            # Execute ready tasks in parallel
            executing = []
            for task in ready:
                if task.id not in completed:
                    executing.append(self._execute_task(task))
            
            if executing:
                await asyncio.gather(*executing, return_exceptions=True)
            
            # Mark completed
            for task in ready:
                if task.status == TaskStatus.COMPLETED:
                    completed.add(task.id)
            
            # Find next ready tasks
            ready = []
            for task in tasks:
                if task.id in completed:
                    continue
                
                # Check if all dependencies are completed
                deps_met = all(
                    dep in completed
                    for dep in task.dependencies
                    if dep in task_map
                )
                
                if deps_met:
                    ready.append(task)
        
        return tasks
    
    async def _execute_task(self, task: Task) -> Task:
        """Execute a single task."""
        logger.info(f"Executing task: {task.name}")
        
        task.status = TaskStatus.IN_PROGRESS
        task.started_at = datetime.now().isoformat()
        
        try:
            # Get the appropriate agent
            agent = self._agents.get(task.agent_role)
            
            if not agent:
                raise ValueError(f"No agent registered for role: {task.agent_role.value}")
            
            # Update agent state
            self._agent_states[task.agent_role].busy = True
            self._agent_states[task.agent_role].current_task = task.id
            
            # Execute based on task type
            result = await self._dispatch_task(agent, task)
            
            # Update task
            task.output_data = result
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.now().isoformat()
            
            # Update agent state
            self._agent_states[task.agent_role].busy = False
            self._agent_states[task.agent_role].current_task = None
            self._agent_states[task.agent_role].completed_tasks += 1
            
            logger.info(f"Task completed: {task.name}")
            
        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            task.completed_at = datetime.now().isoformat()
            
            # Update agent state
            self._agent_states[task.agent_role].busy = False
            self._agent_states[task.agent_role].current_task = None
            self._agent_states[task.agent_role].failed_tasks += 1
            
            logger.error(f"Task failed: {task.name} - {e}")
        
        return task
    
    async def _dispatch_task(self, agent: Any, task: Task) -> Dict[str, Any]:
        """Dispatch task to appropriate agent method."""
        task_type = task.input_data.get("type", "default")
        
        # Try to find a method matching the task type
        method_name = f"process_{task_type}"
        
        if hasattr(agent, method_name):
            method = getattr(agent, method_name)
            if asyncio.iscoroutinefunction(method):
                return await method(task.input_data)
            else:
                return method(task.input_data)
        
        # Default processing method
        if hasattr(agent, "process"):
            if asyncio.iscoroutinefunction(agent.process):
                return await agent.process(task.input_data)
            else:
                return agent.process(task.input_data)
        
        raise ValueError(f"Agent {task.agent_role.value} has no suitable method")
    
    async def _workflow_model_replacement(self, params: Dict[str, Any]) -> List[Task]:
        """Create tasks for model replacement workflow."""
        tasks = []
        
        # Task 1: Analyze source model
        tasks.append(Task(
            id="analyze_source",
            name="Analyze Source Model",
            description="Analyze the source model for compatibility",
            agent_role=AgentRole.MODEL_MATCHER,
            input_data={
                "type": "analyze",
                "model_path": params.get("source_model"),
                "model_type": "source"
            }
        ))
        
        # Task 2: Analyze target model
        tasks.append(Task(
            id="analyze_target",
            name="Analyze Target Model",
            description="Analyze the target model for compatibility",
            agent_role=AgentRole.MODEL_MATCHER,
            input_data={
                "type": "analyze",
                "model_path": params.get("target_model"),
                "model_type": "target"
            }
        ))
        
        # Task 3: Match models (depends on 1 and 2)
        tasks.append(Task(
            id="match_models",
            name="Match Models",
            description="Find compatibility between source and target",
            agent_role=AgentRole.MODEL_MATCHER,
            input_data={
                "type": "match",
                "source_model": params.get("source_model"),
                "target_model": params.get("target_model")
            },
            dependencies=["analyze_source", "analyze_target"]
        ))
        
        # Task 4: Retarget skeleton (depends on 3)
        tasks.append(Task(
            id="retarget_skeleton",
            name="Retarget Skeleton",
            description="Retarget skeleton from source to target",
            agent_role=AgentRole.SKELETON_ADAPTER,
            input_data={
                "type": "retarget",
                "source_model": params.get("source_model"),
                "target_model": params.get("target_model")
            },
            dependencies=["match_models"]
        ))
        
        # Task 5: Quality check (depends on 4)
        tasks.append(Task(
            id="quality_check",
            name="Quality Check",
            description="Check the quality of the mod",
            agent_role=AgentRole.QUALITY_CHECKER,
            input_data={
                "type": "check",
                "mod_path": params.get("output_dir"),
                "source_model": params.get("source_model"),
                "target_model": params.get("target_model")
            },
            dependencies=["retarget_skeleton"]
        ))
        
        return tasks
    
    async def _workflow_skeleton_retarget(self, params: Dict[str, Any]) -> List[Task]:
        """Create tasks for skeleton retarget workflow."""
        tasks = []
        
        # Task 1: Analyze skeletons
        tasks.append(Task(
            id="analyze_skeletons",
            name="Analyze Skeletons",
            description="Analyze source and target skeletons",
            agent_role=AgentRole.SKELETON_ADAPTER,
            input_data={
                "type": "analyze",
                "source_skeleton": params.get("source_skeleton"),
                "target_skeleton": params.get("target_skeleton")
            }
        ))
        
        # Task 2: Generate mapping (depends on 1)
        tasks.append(Task(
            id="generate_mapping",
            name="Generate Bone Mapping",
            description="Generate bone mapping between skeletons",
            agent_role=AgentRole.SKELETON_ADAPTER,
            input_data={
                "type": "map",
                "source_skeleton": params.get("source_skeleton"),
                "target_skeleton": params.get("target_skeleton")
            },
            dependencies=["analyze_skeletons"]
        ))
        
        # Task 3: Validate mapping (depends on 2)
        tasks.append(Task(
            id="validate_mapping",
            name="Validate Bone Mapping",
            description="Validate the generated bone mapping",
            agent_role=AgentRole.QUALITY_CHECKER,
            input_data={
                "type": "validate_mapping",
                "mapping": "from_generate_mapping"
            },
            dependencies=["generate_mapping"]
        ))
        
        return tasks
    
    async def _workflow_quality_check(self, params: Dict[str, Any]) -> List[Task]:
        """Create tasks for quality check workflow."""
        tasks = []
        
        # Single task: Quality check
        tasks.append(Task(
            id="quality_check",
            name="Quality Check",
            description="Perform comprehensive quality check",
            agent_role=AgentRole.QUALITY_CHECKER,
            input_data={
                "type": "full_check",
                "mod_path": params.get("mod_path"),
                "game": params.get("game")
            }
        ))
        
        return tasks
    
    def get_agent_status(self) -> Dict[str, Any]:
        """Get status of all agents."""
        status = {}
        
        for role, state in self._agent_states.items():
            status[role.value] = {
                "busy": state.busy,
                "current_task": state.current_task,
                "completed_tasks": state.completed_tasks,
                "failed_tasks": state.failed_tasks
            }
        
        return status
    
    def get_task_status(self) -> List[Dict[str, Any]]:
        """Get status of all tasks."""
        return [
            {
                "id": t.id,
                "name": t.name,
                "status": t.status.value,
                "agent": t.agent_role.value,
                "started_at": t.started_at,
                "completed_at": t.completed_at,
                "error": t.error
            }
            for t in self._tasks.values()
        ]
