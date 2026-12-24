"""Core package initializer for NEXORA-AI-STUDIO.

Exports the central orchestration engines, routers, schedulers, lifecycle
controllers, canon/theme defaults, and shared singleton instances.
"""

from __future__ import annotations

from core.context_manager import ContextFrame, ContextManager, context_manager
from core.event_system import DeadLetterEntry, Event, EventBus, Subscription, event_bus
from core.model_router import (
    DEFAULT_MODEL_SPECS,
    ModelRouter,
    ModelSpec,
    ProviderHealth,
    RoutingDecision,
    model_router,
)
from core.omni_engine import (
    DEFAULT_FORBIDDEN_CANON_TERMS,
    DEFAULT_PROVIDER_COST_PER_1K,
    MIDNIGHT_CYAN_THEME,
    OmniEngine,
    OmniRequest,
    OmniResult,
    omni_engine,
)
from core.planning_engine import (
    PLAN_TEMPLATES,
    ExecutionPlan,
    PlanningEngine,
    PlanRequest,
    PlanStep,
    planning_engine,
)
from core.plugin_manager import (
    PluginHook,
    PluginInstance,
    PluginManager,
    PluginMetadata,
    plugin_manager,
)
from core.reasoning_engine import (
    REASONING_MODES,
    ReasoningEngine,
    ReasoningRequest,
    ReasoningResult,
    ReasoningStep,
    reasoning_engine,
)
from core.self_correction import (
    CorrectionIssue,
    CorrectionPass,
    CorrectionRequest,
    CorrectionResult,
    CustomValidator,
    RepairCallback,
    SelfCorrectionEngine,
    self_correction_engine,
)
from core.system_controller import SystemController, SystemStatus, system_controller
from core.task_orchestrator import (
    OrchestrationResult,
    TaskHandler,
    TaskNode,
    TaskOrchestrator,
    task_orchestrator,
)
from core.workflow_engine import (
    WorkflowDefinition,
    WorkflowEngine,
    WorkflowRunRecord,
    workflow_engine,
)
from core.workflow_scheduler import ScheduledJob, WorkflowScheduler, workflow_scheduler

__version__ = "2.1.0"

__all__ = [
    "__version__",
    # Context Manager
    "ContextFrame",
    "ContextManager",
    "context_manager",
    # Event System
    "DeadLetterEntry",
    "Event",
    "EventBus",
    "Subscription",
    "event_bus",
    # Model Router
    "DEFAULT_MODEL_SPECS",
    "ModelRouter",
    "ModelSpec",
    "ProviderHealth",
    "RoutingDecision",
    "model_router",
    # Omni Engine
    "DEFAULT_FORBIDDEN_CANON_TERMS",
    "DEFAULT_PROVIDER_COST_PER_1K",
    "MIDNIGHT_CYAN_THEME",
    "OmniEngine",
    "OmniRequest",
    "OmniResult",
    "omni_engine",
    # Planning Engine
    "PLAN_TEMPLATES",
    "ExecutionPlan",
    "PlanningEngine",
    "PlanRequest",
    "PlanStep",
    "planning_engine",
    # Plugin Manager
    "PluginHook",
    "PluginInstance",
    "PluginManager",
    "PluginMetadata",
    "plugin_manager",
    # Reasoning Engine
    "REASONING_MODES",
    "ReasoningEngine",
    "ReasoningRequest",
    "ReasoningResult",
    "ReasoningStep",
    "reasoning_engine",
    # Self-Correction Engine
    "CorrectionIssue",
    "CorrectionPass",
    "CorrectionRequest",
    "CorrectionResult",
    "CustomValidator",
    "RepairCallback",
    "SelfCorrectionEngine",
    "self_correction_engine",
    # System Controller
    "SystemController",
    "SystemStatus",
    "system_controller",
    # Task Orchestrator
    "OrchestrationResult",
    "TaskHandler",
    "TaskNode",
    "TaskOrchestrator",
    "task_orchestrator",
    # Workflow Engine
    "WorkflowDefinition",
    "WorkflowEngine",
    "WorkflowRunRecord",
    "workflow_engine",
    # Workflow Scheduler
    "ScheduledJob",
    "WorkflowScheduler",
    "workflow_scheduler",
]
