"""Planning Engine (v1.0.0) for NEXORA-AI-STUDIO.

Decomposes goals into structured, dependency-aware execution plans, converts
plans into TaskOrchestrator TaskNode graphs, estimates durations/costs, and
integrates canon guards for THE ABYSSENT and manhwa/media pipelines.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from core.omni_engine import OmniEngine, omni_engine
from core.task_orchestrator import TaskNode
from utils.exceptions import ValidationError
from utils.helpers import generate_id, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)

PLAN_TEMPLATES: Dict[str, List[tuple[str, str, str, int, float]]] = {
    "manhwa_chapter": [
        ("canon_check", "bible", "Verify lore, faction alliances, and age-mode constraints.", 15, 0.0005),
        ("script_draft", "script", "Draft scene beats, dialogue, and pacing for the chapter.", 45, 0.0015),
        ("panel_layout", "panel", "Map 2-3 vertical scroll panels per page with camera angles.", 40, 0.0015),
        ("visual_pass", "visual", "Generate clean line art, cel-shading, and lighting specs.", 60, 0.0025),
        ("quality_audit", "quality", "Audit canon consistency, line sharpness, and export readiness.", 25, 0.0010),
    ],
    "shorts_reel": [
        ("hook_script", "script", "Craft a 3-second opening hook and concise voiceover script.", 25, 0.0010),
        ("character_sheets", "character", "Lock character silhouettes, expressions, and costume details.", 35, 0.0015),
        ("visual_frames", "visual", "Produce keyframe visuals with consistent palette.", 50, 0.0020),
        ("video_render", "video", "Assemble voiceover, subtitles, and final vertical export.", 60, 0.0025),
    ],
    "world_bible": [
        ("faction_map", "bible", "Define factions, power dynamics, and political leverage.", 40, 0.0015),
        ("timeline_audit", "story", "Align regression eras, milestones, and foreshadowing.", 35, 0.0015),
        ("canon_guard_rules", "quality", "Register forbidden terms and continuity invariants.", 20, 0.0005),
    ],
    "general": [
        ("scope_analysis", "story", "Clarify objective, inputs, and acceptance criteria.", 15, 0.0005),
        ("core_execution", "script", "Execute primary deliverable with canon checks.", 45, 0.0015),
        ("verification", "quality", "Review output quality, edge cases, and formatting.", 20, 0.0005),
    ],
}


@dataclass
class PlanStep:
    """Single planned stage in an execution blueprint."""

    step_id: str
    name: str
    task_type: str
    objective: str
    depends_on: List[str] = field(default_factory=list)
    estimated_seconds: int = 30
    estimated_cost_usd: float = 0.001
    character_age_mode: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "name": self.name,
            "task_type": self.task_type,
            "objective": self.objective,
            "depends_on": list(self.depends_on),
            "estimated_seconds": self.estimated_seconds,
            "estimated_cost_usd": self.estimated_cost_usd,
            "character_age_mode": self.character_age_mode,
            "metadata": dict(self.metadata),
        }


@dataclass
class PlanRequest:
    """Normalized input for PlanningEngine."""

    goal: str
    template: str = "general"
    project_id: str = "the_abyssent"
    constraints: List[str] = field(default_factory=list)
    character_age_mode: Optional[str] = None
    enforce_canon: bool = True
    budget_usd: Optional[float] = None
    plan_id: str = field(default_factory=lambda: generate_id("plan"))
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class ExecutionPlan:
    """Structured plan returned by PlanningEngine."""

    plan_id: str
    project_id: str
    goal: str
    template: str
    steps: List[PlanStep] = field(default_factory=list)
    total_estimated_seconds: int = 0
    total_estimated_cost_usd: float = 0.0
    canon_violations: List[str] = field(default_factory=list)
    duration_ms: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "project_id": self.project_id,
            "goal": self.goal,
            "template": self.template,
            "steps": [s.to_dict() for s in self.steps],
            "total_estimated_seconds": self.total_estimated_seconds,
            "total_estimated_cost_usd": self.total_estimated_cost_usd,
            "canon_violations": list(self.canon_violations),
            "duration_ms": self.duration_ms,
            "metadata": dict(self.metadata),
        }


class PlanningEngine:
    """Goal-to-DAG planner with budget trimming, canon checks, and TaskNode export."""

    VERSION = "1.0.0"

    def __init__(
        self,
        engine: OmniEngine = omni_engine,
        custom_templates: Optional[Dict[str, List[tuple[str, str, str, int, float]]]] = None,
    ) -> None:
        self.engine = engine
        self.templates: Dict[str, List[tuple[str, str, str, int, float]]] = {
            **PLAN_TEMPLATES,
            **(custom_templates or {}),
        }

    def list_templates(self) -> List[str]:
        return sorted(self.templates.keys())

    def create_plan(
        self,
        request: PlanRequest,
        custom_steps: Optional[List[PlanStep]] = None,
    ) -> ExecutionPlan:
        """Build a dependency-ordered ExecutionPlan from a goal and template."""
        start = time.monotonic()

        if not request.goal or not request.goal.strip():
            raise ValidationError("PlanRequest goal cannot be empty.")

        template_key = (request.template or "general").strip().lower()
        if custom_steps is not None:
            steps = list(custom_steps)
        else:
            raw_defs = self.templates.get(template_key, self.templates["general"])
            steps = []
            prev_name: Optional[str] = None
            for idx, (name, task_type, objective, est_sec, est_cost) in enumerate(raw_defs, start=1):
                deps = [prev_name] if prev_name else []
                constraint_note = (
                    f" Constraints: {'; '.join(request.constraints)}."
                    if request.constraints
                    else ""
                )
                steps.append(
                    PlanStep(
                        step_id=f"{request.plan_id}_s{idx}",
                        name=name,
                        task_type=task_type,
                        objective=f"{objective}{constraint_note}",
                        depends_on=deps,
                        estimated_seconds=est_sec,
                        estimated_cost_usd=est_cost,
                        character_age_mode=request.character_age_mode,
                        metadata={"goal": request.goal.strip()},
                    )
                )
                prev_name = name

        # Optional budget-aware trimming (keeps at least the first step)
        trimmed_steps = 0
        if request.budget_usd is not None and request.budget_usd >= 0:
            kept: List[PlanStep] = []
            running_cost = 0.0
            for step in steps:
                if not kept or running_cost + step.estimated_cost_usd <= request.budget_usd:
                    kept.append(step)
                    running_cost += step.estimated_cost_usd
                else:
                    trimmed_steps += 1
            steps = kept

        canon_violations = (
            self.engine.check_canon(" ".join([request.goal, *request.constraints]))
            if request.enforce_canon
            else []
        )

        total_seconds = sum(s.estimated_seconds for s in steps)
        total_cost = round(sum(s.estimated_cost_usd for s in steps), 6)
        duration_ms = int((time.monotonic() - start) * 1000)

        logger.info(
            f"PlanningEngine v{self.VERSION} created plan={request.plan_id} "
            f"template={template_key} steps={len(steps)} est_cost=${total_cost}"
        )

        return ExecutionPlan(
            plan_id=request.plan_id,
            project_id=request.project_id,
            goal=request.goal.strip(),
            template=template_key,
            steps=steps,
            total_estimated_seconds=total_seconds,
            total_estimated_cost_usd=total_cost,
            canon_violations=canon_violations,
            duration_ms=duration_ms,
            metadata={
                "trimmed_steps": trimmed_steps,
                "character_age_mode": request.character_age_mode,
                "enforce_canon": request.enforce_canon,
            },
        )

    def to_task_nodes(
        self,
        plan: ExecutionPlan,
        handler_map: Optional[Dict[str, Callable[..., Any]]] = None,
    ) -> List[TaskNode]:
        """Convert an ExecutionPlan into TaskOrchestrator TaskNode objects."""
        handlers = handler_map or {}
        nodes: List[TaskNode] = []
        for step in plan.steps:
            prompt = (
                f"Goal: {plan.goal}
"
                f"Stage: {step.name}
"
                f"Objective: {step.objective}"
            )
            nodes.append(
                TaskNode(
                    name=step.name,
                    task_type=step.task_type,
                    prompt=prompt,
                    depends_on=list(step.depends_on),
                    character_age_mode=step.character_age_mode,
                    metadata={
                        "plan_id": plan.plan_id,
                        "step_id": step.step_id,
                        "estimated_seconds": step.estimated_seconds,
                        "estimated_cost_usd": step.estimated_cost_usd,
                    },
                    handler=handlers.get(step.name) or handlers.get(step.task_type),
                )
            )
        return nodes


# Default shared PlanningEngine instance
planning_engine = PlanningEngine()
