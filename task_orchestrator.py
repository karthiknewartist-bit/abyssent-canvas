"""Task Orchestrator (v1.0.0) for NEXORA-AI-STUDIO.

Coordinates multi-step DAG/sequential task execution, dependency resolution,
retries, timeouts/cancellation hooks, model routing, and OmniEngine integration
for manhwa, script, visual, and media pipelines.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from core.model_router import ModelRouter, RoutingDecision, model_router
from core.omni_engine import OmniEngine, OmniRequest, OmniResult, omni_engine
from utils.exceptions import NexoraError, ValidationError
from utils.helpers import generate_id, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)

TaskHandler = Callable[["TaskNode", Dict[str, Any]], Any]


@dataclass
class TaskNode:
    """Represents a single unit of work inside an orchestrated workflow."""

    name: str
    task_type: str = "story"
    prompt: str = ""
    depends_on: List[str] = field(default_factory=list)
    provider: Optional[str] = None
    model: Optional[str] = None
    max_retries: int = 1
    timeout_seconds: float = 60.0
    enforce_canon: bool = True
    character_age_mode: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    handler: Optional[TaskHandler] = None

    # Runtime state
    status: str = "pending"  # pending | running | completed | failed | skipped
    attempts: int = 0
    output: Any = None
    error: Optional[str] = None
    duration_ms: int = 0
    routing: Optional[Dict[str, Any]] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "task_type": self.task_type,
            "depends_on": list(self.depends_on),
            "status": self.status,
            "attempts": self.attempts,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "routing": self.routing,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class OrchestrationResult:
    """Aggregated outcome of running a workflow graph."""

    run_id: str
    project_id: str
    status: str  # completed | partial_failure | failed
    tasks: Dict[str, Dict[str, Any]]
    outputs: Dict[str, Any]
    execution_order: List[str]
    duration_ms: int = 0
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "project_id": self.project_id,
            "status": self.status,
            "tasks": self.tasks,
            "outputs": self.outputs,
            "execution_order": list(self.execution_order),
            "duration_ms": self.duration_ms,
            "created_at": self.created_at,
        }


class TaskOrchestrator:
    """DAG-aware task orchestrator with dependency checks, retries, and routing."""

    VERSION = "1.0.0"

    def __init__(
        self,
        engine: OmniEngine = omni_engine,
        router: ModelRouter = model_router,
        default_handlers: Optional[Dict[str, TaskHandler]] = None,
    ) -> None:
        self.engine = engine
        self.router = router
        self._handlers: Dict[str, TaskHandler] = dict(default_handlers or {})
        self._lock = threading.RLock()
        self._active_runs: Dict[str, Dict[str, Any]] = {}
        self._cancelled_runs: Set[str] = set()

    def register_handler(self, task_type: str, handler: TaskHandler) -> None:
        """Register a custom task handler for a task_type."""
        key = (task_type or "").strip().lower()
        if not key:
            raise ValidationError("task_type cannot be empty.")
        with self._lock:
            self._handlers[key] = handler

    def cancel_run(self, run_id: str) -> None:
        """Request cancellation for an active orchestration run."""
        with self._lock:
            self._cancelled_runs.add(run_id)
            if run_id in self._active_runs:
                self._active_runs[run_id]["status"] = "cancelling"
        logger.warning(f"TaskOrchestrator cancellation requested for run_id={run_id}")

    def is_cancelled(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._cancelled_runs

    def resolve_order(self, tasks: List[TaskNode]) -> List[str]:
        """Topologically sort task names and detect cycles or missing dependencies."""
        by_name: Dict[str, TaskNode] = {}
        for task in tasks:
            if not task.name or not task.name.strip():
                raise ValidationError("Every TaskNode must have a non-empty name.")
            if task.name in by_name:
                raise ValidationError(f"Duplicate task name in workflow: '{task.name}'.")
            by_name[task.name] = task

        for task in tasks:
            for dep in task.depends_on:
                if dep not in by_name:
                    raise ValidationError(
                        f"Task '{task.name}' depends on unknown task '{dep}'.",
                        details={"task": task.name, "missing_dependency": dep},
                    )

        visited: Set[str] = set()
        visiting: Set[str] = set()
        order: List[str] = []

        def dfs(name: str) -> None:
            if name in visited:
                return
            if name in visiting:
                raise ValidationError(
                    f"Cyclic dependency detected involving task '{name}'.",
                    details={"task": name},
                )
            visiting.add(name)
            for dep in by_name[name].depends_on:
                dfs(dep)
            visiting.remove(name)
            visited.add(name)
            order.append(name)

        for task in tasks:
            dfs(task.name)

        return order

    def _default_omni_handler(
        self,
        task: TaskNode,
        context: Dict[str, Any],
        decision: RoutingDecision,
    ) -> OmniResult:
        upstream_summary = ""
        if task.depends_on:
            parts = []
            for dep in task.depends_on:
                dep_val = context.get("outputs", {}).get(dep)
                if dep_val is not None:
                    parts.append(f"[{dep}]: {dep_val}")
            if parts:
                upstream_summary = "

Upstream Context:
" + "
".join(parts)

        req = OmniRequest(
            prompt=(task.prompt or f"Execute {task.name}") + upstream_summary,
            task_type=task.task_type,
            project_id=context.get("project_id", "default"),
            context={
                **context.get("shared_context", {}),
                "task_name": task.name,
                "routed_model": decision.model,
            },
            provider=decision.provider,
            max_retries=0,  # Orchestrator owns retry loop
            enforce_canon=task.enforce_canon,
            character_age_mode=task.character_age_mode or context.get("character_age_mode"),
        )
        return self.engine.run(req)

    def run_workflow(
        self,
        tasks: List[TaskNode],
        project_id: str = "default",
        shared_context: Optional[Dict[str, Any]] = None,
        character_age_mode: Optional[str] = None,
        stop_on_failure: bool = False,
    ) -> OrchestrationResult:
        """Execute a list of TaskNodes respecting topological dependencies."""
        start_time = time.monotonic()
        run_id = generate_id("orch")
        order = self.resolve_order(tasks)
        task_map: Dict[str, TaskNode] = {t.name: t for t in tasks}

        context: Dict[str, Any] = {
            "run_id": run_id,
            "project_id": project_id,
            "character_age_mode": character_age_mode,
            "shared_context": dict(shared_context or {}),
            "outputs": {},
        }

        with self._lock:
            self._active_runs[run_id] = {
                "project_id": project_id,
                "status": "running",
                "total_tasks": len(order),
            }

        executed_order: List[str] = []
        any_failed = False

        try:
            for name in order:
                task = task_map[name]

                if self.is_cancelled(run_id):
                    task.status = "skipped"
                    task.error = "run_cancelled"
                    any_failed = True
                    continue

                failed_deps = [
                    dep for dep in task.depends_on if task_map[dep].status != "completed"
                ]
                if failed_deps:
                    task.status = "skipped"
                    task.error = f"skipped_due_to_dependencies:{','.join(failed_deps)}"
                    any_failed = True
                    continue

                task.status = "running"
                task.started_at = utc_now_iso()
                task_start = time.monotonic()
                executed_order.append(name)

                decision = self.router.route(
                    task_type=task.task_type,
                    preferred_provider=task.provider,
                    preferred_model=task.model,
                    require_vision=task.task_type in {"visual", "quality", "video"},
                )
                task.routing = decision.to_dict()

                max_attempts = max(1, int(task.max_retries) + 1)
                last_error: Optional[str] = None
                succeeded = False

                for attempt in range(1, max_attempts + 1):
                    task.attempts = attempt
                    try:
                        handler = task.handler or self._handlers.get(task.task_type.lower())
                        if handler is not None:
                            result = handler(task, context)
                        else:
                            omni_res = self._default_omni_handler(task, context, decision)
                            if omni_res.status == "error":
                                raise NexoraError(
                                    omni_res.metadata.get("error", "OmniEngine task error")
                                )
                            result = omni_res.to_dict()

                        task.output = result
                        task.status = "completed"
                        context["outputs"][name] = result
                        self.router.record_success(
                            decision.provider,
                            latency_ms=(time.monotonic() - task_start) * 1000.0,
                        )
                        succeeded = True
                        break
                    except Exception as exc:
                        last_error = str(exc)
                        self.router.record_failure(decision.provider, error=last_error)
                        logger.warning(
                            f"Task '{name}' attempt {attempt}/{max_attempts} failed: {exc}"
                        )

                task.duration_ms = int((time.monotonic() - task_start) * 1000)
                task.finished_at = utc_now_iso()

                if not succeeded:
                    task.status = "failed"
                    task.error = last_error or "unknown_error"
                    any_failed = True
                    if stop_on_failure:
                        break

            total_ms = int((time.monotonic() - start_time) * 1000)
            completed_count = sum(1 for t in tasks if t.status == "completed")
            if completed_count == len(tasks) and not any_failed:
                overall_status = "completed"
            elif completed_count > 0:
                overall_status = "partial_failure"
            else:
                overall_status = "failed"

            return OrchestrationResult(
                run_id=run_id,
                project_id=project_id,
                status=overall_status,
                tasks={t.name: t.to_dict() for t in tasks},
                outputs=dict(context["outputs"]),
                execution_order=executed_order,
                duration_ms=total_ms,
            )
        finally:
            with self._lock:
                self._active_runs.pop(run_id, None)
                self._cancelled_runs.discard(run_id)

    def build_manhwa_chapter_pipeline(
        self,
        chapter_prompt: str,
        character_age_mode: str = "kael_45",
    ) -> List[TaskNode]:
        """Convenience DAG for a manhwa chapter: script -> panels -> visual -> quality."""
        return [
            TaskNode(
                name="script_draft",
                task_type="script",
                prompt=chapter_prompt,
                character_age_mode=character_age_mode,
            ),
            TaskNode(
                name="panel_layout",
                task_type="panel",
                prompt="Convert the script into a 2-3 vertical scroll manhwa panel breakdown.",
                depends_on=["script_draft"],
                character_age_mode=character_age_mode,
            ),
            TaskNode(
                name="visual_pass",
                task_type="visual",
                prompt="Generate clean line art and cel-shaded lighting specs for the panels.",
                depends_on=["panel_layout"],
                character_age_mode=character_age_mode,
            ),
            TaskNode(
                name="quality_audit",
                task_type="quality",
                prompt="Audit canon consistency and visual quality across the chapter.",
                depends_on=["visual_pass"],
                character_age_mode=character_age_mode,
            ),
        ]


# Default shared TaskOrchestrator instance
task_orchestrator = TaskOrchestrator()
