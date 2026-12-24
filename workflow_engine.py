"""Workflow Engine (v1.0.0) for NEXORA-AI-STUDIO.

Executes reusable, versioned workflows built from PlanningEngine blueprints
or explicit TaskNode DAGs, with run history tracking, checkpoint snapshots,
pause/resume hooks, and TaskOrchestrator integration.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from core.planning_engine import ExecutionPlan, PlanRequest, PlanningEngine, planning_engine
from core.task_orchestrator import OrchestrationResult, TaskNode, TaskOrchestrator, task_orchestrator
from utils.exceptions import NotFoundError, ValidationError
from utils.helpers import generate_id, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class WorkflowDefinition:
    """Reusable workflow blueprint."""

    name: str
    template: str = "manhwa_chapter"
    version: str = "1.0.0"
    description: str = ""
    default_constraints: List[str] = field(default_factory=list)
    default_age_mode: Optional[str] = None
    custom_steps: Optional[List[TaskNode]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "template": self.template,
            "version": self.version,
            "description": self.description,
            "default_constraints": list(self.default_constraints),
            "default_age_mode": self.default_age_mode,
            "step_count": len(self.custom_steps) if self.custom_steps else None,
            "metadata": dict(self.metadata),
        }


@dataclass
class WorkflowRunRecord:
    """Persisted in-memory record of a workflow execution."""

    run_id: str
    workflow_name: str
    project_id: str
    status: str  # pending | running | completed | partial_failure | failed | paused
    plan_id: Optional[str] = None
    checkpoint_step: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    started_at: str = field(default_factory=utc_now_iso)
    finished_at: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "workflow_name": self.workflow_name,
            "project_id": self.project_id,
            "status": self.status,
            "plan_id": self.plan_id,
            "checkpoint_step": self.checkpoint_step,
            "result": self.result,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
        }


class WorkflowEngine:
    """High-level workflow runner connecting PlanningEngine and TaskOrchestrator."""

    VERSION = "1.0.0"

    def __init__(
        self,
        planner: PlanningEngine = planning_engine,
        orchestrator: TaskOrchestrator = task_orchestrator,
    ) -> None:
        self.planner = planner
        self.orchestrator = orchestrator
        self._lock = threading.RLock()
        self._definitions: Dict[str, WorkflowDefinition] = {}
        self._runs: Dict[str, WorkflowRunRecord] = {}
        self._checkpoints: Dict[str, Dict[str, Any]] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        defaults = [
            WorkflowDefinition(
                name="abyssent_chapter",
                template="manhwa_chapter",
                version="1.0.0",
                description="THE ABYSSENT vertical-scroll manhwa chapter pipeline with canon guard.",
                default_constraints=["No game system", "No dungeons", "2-3 vertical scroll panels"],
                default_age_mode="kael_45",
            ),
            WorkflowDefinition(
                name="shorts_reel_pipeline",
                template="shorts_reel",
                version="1.0.0",
                description="Short-form vertical video workflow with hook, sheets, visuals, and export.",
                default_constraints=["3-second opening hook", "Consistent palette"],
            ),
            WorkflowDefinition(
                name="world_bible_sync",
                template="world_bible",
                version="1.0.0",
                description="Faction politics, timeline continuity, and canon vault verification.",
            ),
        ]
        for wf in defaults:
            self._definitions[wf.name] = wf

    def register_workflow(self, definition: WorkflowDefinition) -> None:
        """Register or replace a named workflow definition."""
        if not definition.name or not definition.name.strip():
            raise ValidationError("WorkflowDefinition name cannot be empty.")
        with self._lock:
            self._definitions[definition.name.strip()] = definition

    def get_workflow(self, name: str) -> WorkflowDefinition:
        with self._lock:
            wf = self._definitions.get(name)
            if wf is None:
                raise NotFoundError(f"Workflow '{name}' not found.")
            return wf

    def list_workflows(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [wf.to_dict() for wf in self._definitions.values()]

    def save_checkpoint(self, run_id: str, step_name: str, state: Dict[str, Any]) -> None:
        """Store a checkpoint snapshot for a workflow run."""
        with self._lock:
            self._checkpoints[run_id] = {
                "run_id": run_id,
                "step_name": step_name,
                "saved_at": utc_now_iso(),
                "state": dict(state),
            }
            if run_id in self._runs:
                self._runs[run_id].checkpoint_step = step_name

    def get_checkpoint(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            cp = self._checkpoints.get(run_id)
            return dict(cp) if cp else None

    def get_run(self, run_id: str) -> WorkflowRunRecord:
        with self._lock:
            rec = self._runs.get(run_id)
            if rec is None:
                raise NotFoundError(f"Workflow run '{run_id}' not found.")
            return rec

    def list_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            records = list(self._runs.values())[-max(1, limit) :]
            return [r.to_dict() for r in reversed(records)]

    def run_workflow(
        self,
        workflow_name: str,
        goal: str,
        project_id: str = "the_abyssent",
        constraints: Optional[List[str]] = None,
        character_age_mode: Optional[str] = None,
        budget_usd: Optional[float] = None,
        handler_map: Optional[Dict[str, Callable[..., Any]]] = None,
        stop_on_failure: bool = False,
    ) -> WorkflowRunRecord:
        """Plan and execute a registered workflow end-to-end."""
        wf = self.get_workflow(workflow_name)
        run_id = generate_id("wfrun")
        merged_constraints = list(wf.default_constraints) + list(constraints or [])
        age_mode = character_age_mode or wf.default_age_mode

        record = WorkflowRunRecord(
            run_id=run_id,
            workflow_name=wf.name,
            project_id=project_id,
            status="running",
        )
        with self._lock:
            self._runs[run_id] = record

        start = time.monotonic()
        try:
            plan: ExecutionPlan = self.planner.create_plan(
                PlanRequest(
                    goal=goal,
                    template=wf.template,
                    project_id=project_id,
                    constraints=merged_constraints,
                    character_age_mode=age_mode,
                    budget_usd=budget_usd,
                )
            )
            record.plan_id = plan.plan_id
            self.save_checkpoint(run_id, "planned", {"plan": plan.to_dict()})

            nodes: List[TaskNode] = (
                list(wf.custom_steps)
                if wf.custom_steps is not None
                else self.planner.to_task_nodes(plan, handler_map=handler_map)
            )

            orch_result: OrchestrationResult = self.orchestrator.run_workflow(
                tasks=nodes,
                project_id=project_id,
                shared_context={
                    "workflow_name": wf.name,
                    "plan_id": plan.plan_id,
                    "constraints": merged_constraints,
                },
                character_age_mode=age_mode,
                stop_on_failure=stop_on_failure,
            )

            record.result = {
                "plan": plan.to_dict(),
                "orchestration": orch_result.to_dict(),
            }
            record.status = orch_result.status
            record.checkpoint_step = (
                orch_result.execution_order[-1] if orch_result.execution_order else "planned"
            )
            record.finished_at = utc_now_iso()
            logger.info(
                f"WorkflowEngine completed run_id={run_id} workflow={wf.name} "
                f"status={record.status} elapsed_ms={int((time.monotonic() - start) * 1000)}"
            )
            return record
        except Exception as exc:
            record.status = "failed"
            record.error = str(exc)
            record.finished_at = utc_now_iso()
            logger.error(f"WorkflowEngine failed run_id={run_id} workflow={wf.name}: {exc}")
            raise


# Default shared WorkflowEngine instance
workflow_engine = WorkflowEngine()
