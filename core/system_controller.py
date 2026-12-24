"""System Controller (v1.0.0) for NEXORA-AI-STUDIO.

Central runtime facade that wires together OmniEngine, ModelRouter,
TaskOrchestrator, PlanningEngine, WorkflowEngine, WorkflowScheduler,
PluginManager, EventBus, SecretManager, and CacheManager—providing unified
health checks, canon/theme defaults, safe execution entrypoints, and
graceful startup/shutdown lifecycle management.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from core.event_system import EventBus, event_bus
from core.model_router import ModelRouter, model_router
from core.omni_engine import (
    MIDNIGHT_CYAN_THEME,
    OmniEngine,
    OmniRequest,
    OmniResult,
    omni_engine,
)
from core.planning_engine import ExecutionPlan, PlanRequest, PlanningEngine, planning_engine
from core.plugin_manager import PluginManager, plugin_manager
from core.task_orchestrator import OrchestrationResult, TaskNode, TaskOrchestrator, task_orchestrator
from core.workflow_engine import WorkflowEngine, WorkflowRunRecord, workflow_engine
from core.workflow_scheduler import WorkflowScheduler, workflow_scheduler
from security.secret_manager import SecretManager, secret_manager
from utils.cache_manager import CacheManager, cache_manager
from utils.exceptions import ValidationError
from utils.helpers import generate_id, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SystemStatus:
    """Point-in-time health and subsystem snapshot for NEXORA-AI-STUDIO."""

    app_name: str
    version: str
    state: str  # initialized | running | stopped | degraded
    uptime_seconds: float
    started_at: Optional[str]
    theme: Dict[str, str] = field(default_factory=lambda: dict(MIDNIGHT_CYAN_THEME))
    secrets: Dict[str, Any] = field(default_factory=dict)
    cache: Dict[str, Any] = field(default_factory=dict)
    router_health: Dict[str, Any] = field(default_factory=dict)
    omni_metrics: Dict[str, Any] = field(default_factory=dict)
    event_bus: Dict[str, Any] = field(default_factory=dict)
    plugins_count: int = 0
    workflows_count: int = 0
    scheduled_jobs_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "app_name": self.app_name,
            "version": self.version,
            "state": self.state,
            "uptime_seconds": self.uptime_seconds,
            "started_at": self.started_at,
            "theme": dict(self.theme),
            "secrets": dict(self.secrets),
            "cache": dict(self.cache),
            "router_health": dict(self.router_health),
            "omni_metrics": dict(self.omni_metrics),
            "event_bus": dict(self.event_bus),
            "plugins_count": self.plugins_count,
            "workflows_count": self.workflows_count,
            "scheduled_jobs_count": self.scheduled_jobs_count,
        }


class SystemController:
    """Unified runtime controller coordinating NEXORA-AI-STUDIO subsystems."""

    APP_NAME = "NEXORA-AI-STUDIO"
    VERSION = "1.0.0"

    def __init__(
        self,
        engine: OmniEngine = omni_engine,
        router: ModelRouter = model_router,
        orchestrator: TaskOrchestrator = task_orchestrator,
        planner: PlanningEngine = planning_engine,
        workflows: WorkflowEngine = workflow_engine,
        scheduler: WorkflowScheduler = workflow_scheduler,
        plugins: PluginManager = plugin_manager,
        events: EventBus = event_bus,
        secrets: SecretManager = secret_manager,
        cache: CacheManager = cache_manager,
        auto_bridge_events: bool = True,
    ) -> None:
        self.engine = engine
        self.router = router
        self.orchestrator = orchestrator
        self.planner = planner
        self.workflows = workflows
        self.scheduler = scheduler
        self.plugins = plugins
        self.events = events
        self.secrets = secrets
        self.cache = cache

        self._lock = threading.RLock()
        self._state = "initialized"
        self._started_at: Optional[str] = None
        self._start_monotonic: Optional[float] = None
        self._shutdown_callbacks: List[Callable[[], None]] = []
        self._event_bridge_sub_id: Optional[str] = None

        if auto_bridge_events:
            self.enable_event_bridge()

    def enable_event_bridge(self, pattern: str = "*") -> str:
        """Bridge EventBus events into PluginManager hooks if not already bridged."""
        with self._lock:
            if self._event_bridge_sub_id is None:
                self._event_bridge_sub_id = self.events.bridge_plugin_manager(
                    self.plugins, pattern=pattern, hook_name="on_event"
                )
            return self._event_bridge_sub_id

    def register_shutdown_callback(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._shutdown_callbacks.append(callback)

    def startup(
        self,
        start_scheduler: bool = False,
        poll_interval_seconds: float = 5.0,
        plugin_dir: Optional[str] = None,
    ) -> SystemStatus:
        """Initialize runtime state, optional plugins, and optional background scheduler."""
        with self._lock:
            if self._state != "running":
                self._state = "running"
                self._started_at = utc_now_iso()
                self._start_monotonic = time.monotonic()

        if plugin_dir:
            self.plugins.discover_directory(plugin_dir)

        if start_scheduler:
            self.scheduler.start_background(poll_interval_seconds=poll_interval_seconds)

        self.events.emit(
            "system.startup",
            payload={
                "app_name": self.APP_NAME,
                "version": self.VERSION,
                "scheduler_started": start_scheduler,
            },
            source="system_controller",
        )
        logger.info(f"{self.APP_NAME} v{self.VERSION} started.")
        return self.get_status()

    def shutdown(self) -> None:
        """Gracefully stop background jobs, run shutdown hooks, and update state."""
        self.events.emit(
            "system.shutdown",
            payload={"app_name": self.APP_NAME, "version": self.VERSION},
            source="system_controller",
        )
        try:
            self.scheduler.stop_background()
        except Exception as exc:
            logger.warning(f"Scheduler stop warning: {exc}")

        with self._lock:
            callbacks = list(self._shutdown_callbacks)
            self._state = "stopped"

        for cb in callbacks:
            try:
                cb()
            except Exception as exc:
                logger.warning(f"Shutdown callback error: {exc}")

        logger.info(f"{self.APP_NAME} shutdown complete.")

    def execute_prompt(
        self,
        prompt: str,
        task_type: str = "story",
        project_id: str = "the_abyssent",
        provider: Optional[str] = None,
        character_age_mode: Optional[str] = None,
        enforce_canon: bool = True,
        budget_usd: Optional[float] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> OmniResult:
        """Single-call guarded execution through OmniEngine + EventBus telemetry."""
        if not prompt or not prompt.strip():
            raise ValidationError("Prompt cannot be empty.")

        request = OmniRequest(
            prompt=prompt.strip(),
            task_type=task_type,
            project_id=project_id,
            provider=provider,
            character_age_mode=character_age_mode,
            enforce_canon=enforce_canon,
            budget_usd=budget_usd,
            context=dict(context or {}),
        )
        result = self.engine.run(request)
        self.events.emit(
            "engine.executed",
            payload={
                "request_id": result.request_id,
                "task_type": result.task_type,
                "status": result.status,
                "quality_score": result.quality_score,
                "canon_violations": result.canon_violations,
            },
            source="system_controller",
            project_id=project_id,
        )
        return result

    def create_plan(
        self,
        goal: str,
        template: str = "manhwa_chapter",
        project_id: str = "the_abyssent",
        constraints: Optional[List[str]] = None,
        character_age_mode: Optional[str] = None,
        budget_usd: Optional[float] = None,
    ) -> ExecutionPlan:
        """Generate an execution plan via PlanningEngine."""
        return self.planner.create_plan(
            PlanRequest(
                goal=goal,
                template=template,
                project_id=project_id,
                constraints=list(constraints or []),
                character_age_mode=character_age_mode,
                budget_usd=budget_usd,
            )
        )

    def run_workflow(
        self,
        workflow_name: str,
        goal: str,
        project_id: str = "the_abyssent",
        constraints: Optional[List[str]] = None,
        character_age_mode: Optional[str] = None,
        budget_usd: Optional[float] = None,
    ) -> WorkflowRunRecord:
        """Run a registered workflow and emit completion events."""
        record = self.workflows.run_workflow(
            workflow_name=workflow_name,
            goal=goal,
            project_id=project_id,
            constraints=constraints,
            character_age_mode=character_age_mode,
            budget_usd=budget_usd,
        )
        self.events.emit(
            "workflow.completed",
            payload={
                "run_id": record.run_id,
                "workflow_name": record.workflow_name,
                "status": record.status,
            },
            source="system_controller",
            project_id=project_id,
        )
        return record

    def run_tasks(
        self,
        tasks: List[TaskNode],
        project_id: str = "the_abyssent",
        character_age_mode: Optional[str] = None,
    ) -> OrchestrationResult:
        """Execute an explicit TaskNode DAG via TaskOrchestrator."""
        return self.orchestrator.run_workflow(
            tasks=tasks,
            project_id=project_id,
            character_age_mode=character_age_mode,
        )

    def get_status(self) -> SystemStatus:
        """Aggregate health, metrics, cache, secret, and subsystem counts."""
        with self._lock:
            state = self._state
            started_at = self._started_at
            uptime = (
                round(time.monotonic() - self._start_monotonic, 2)
                if self._start_monotonic is not None
                else 0.0
            )

        secret_report = {
            k: {"configured": v.get("configured", False), "placeholder": v.get("placeholder", False)}
            for k, v in self.secrets.status_report().items()
        }
        router_report = self.router.health_report()
        any_unhealthy = any(not h.get("healthy", True) for h in router_report.values())
        if state == "running" and any_unhealthy:
            state = "degraded"

        return SystemStatus(
            app_name=self.APP_NAME,
            version=self.VERSION,
            state=state,
            uptime_seconds=uptime,
            started_at=started_at,
            secrets=secret_report,
            cache=self.cache.stats(),
            router_health=router_report,
            omni_metrics=self.engine.get_metrics(),
            event_bus=self.events.stats(),
            plugins_count=len(self.plugins.list_plugins()),
            workflows_count=len(self.workflows.list_workflows()),
            scheduled_jobs_count=len(self.scheduler.list_jobs()),
        )

    def health_check(self) -> Dict[str, Any]:
        """Return a lightweight JSON-serializable health payload."""
        status = self.get_status()
        return {
            "ok": status.state in {"initialized", "running", "degraded"},
            "request_id": generate_id("hc"),
            "status": status.to_dict(),
        }


# Default shared SystemController instance
system_controller = SystemController()
