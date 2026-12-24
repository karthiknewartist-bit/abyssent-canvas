"""Omni Engine (v2.1.0) for NEXORA-AI-STUDIO.

Coordinates routing, planning, canon vault checks, AI execution, quality review,
bounded self-improvement, semantic/cost-aware caching, telemetry/metrics,
streaming/batch execution, and manhwa/THE ABYSSENT workbench hooks.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from utils.cache_manager import cache_manager
from utils.exceptions import NexoraError, ValidationError
from utils.helpers import compute_sha256, generate_id, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)

# Canon guard defaults for THE ABYSSENT and dark-fantasy political thrillers
DEFAULT_FORBIDDEN_CANON_TERMS = (
    "game system",
    "status window",
    "level up",
    "dungeon",
    "hunter guild",
    "pavan",
)

# Default per-1k-token cost estimates (USD) for cost-aware routing
DEFAULT_PROVIDER_COST_PER_1K: Dict[str, float] = {
    "gemini": 0.0005,
    "openai": 0.0025,
    "local_fallback": 0.0,
}

# ZEN MANHWA STUDIO v4.1 Midnight Cyan palette metadata
MIDNIGHT_CYAN_THEME: Dict[str, str] = {
    "bg": "#090B18",
    "accent_primary": "#8B5CF6",
    "accent_secondary": "#22D3EE",
    "text": "#F8FAFC",
}


@dataclass
class OmniRequest:
    """Normalized execution request passed to OmniEngine."""

    prompt: str
    task_type: str = "story"
    project_id: str = "default"
    context: Dict[str, Any] = field(default_factory=dict)
    provider: Optional[str] = None
    max_retries: int = 1
    auto_improve: bool = True
    enforce_canon: bool = True
    use_cache: bool = True
    cache_ttl: int = 1800
    budget_usd: Optional[float] = None
    character_age_mode: Optional[str] = None  # e.g., "kael_45" or "kael_20"
    request_id: str = field(default_factory=lambda: generate_id("omni"))
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class OmniResult:
    """Structured output returned by OmniEngine."""

    request_id: str
    status: str
    output: str
    task_type: str
    provider_used: str = "local_fallback"
    plan: List[str] = field(default_factory=list)
    canon_violations: List[str] = field(default_factory=list)
    quality_score: float = 0.0
    improvements_applied: int = 0
    duration_ms: int = 0
    cache_hit: bool = False
    estimated_cost_usd: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "output": self.output,
            "task_type": self.task_type,
            "provider_used": self.provider_used,
            "plan": self.plan,
            "canon_violations": self.canon_violations,
            "quality_score": self.quality_score,
            "improvements_applied": self.improvements_applied,
            "duration_ms": self.duration_ms,
            "cache_hit": self.cache_hit,
            "estimated_cost_usd": self.estimated_cost_usd,
            "metadata": self.metadata,
        }


class OmniEngine:
    """Central orchestration engine with routing, caching, budgets, telemetry, and review."""

    VERSION = "2.1.0"

    def __init__(
        self,
        ai_executor: Optional[Callable[[OmniRequest, List[str]], Dict[str, Any]]] = None,
        forbidden_terms: Optional[List[str]] = None,
        cost_per_1k: Optional[Dict[str, float]] = None,
        enable_cache: bool = True,
    ) -> None:
        self._ai_executor = ai_executor
        self.forbidden_terms: List[str] = [
            t.lower() for t in (forbidden_terms or DEFAULT_FORBIDDEN_CANON_TERMS)
        ]
        self.cost_per_1k: Dict[str, float] = dict(cost_per_1k or DEFAULT_PROVIDER_COST_PER_1K)
        self.enable_cache = enable_cache
        self._hooks: Dict[str, List[Callable[[Dict[str, Any]], None]]] = {
            "before_run": [],
            "after_run": [],
            "on_canon_violation": [],
        }
        self._metrics_lock = threading.RLock()
        self._metrics: Dict[str, Any] = {
            "total_runs": 0,
            "completed_runs": 0,
            "warning_runs": 0,
            "error_runs": 0,
            "cache_hits": 0,
            "total_duration_ms": 0,
            "total_estimated_cost_usd": 0.0,
            "by_task_type": {},
            "by_provider": {},
        }
        self._task_routes: Dict[str, str] = {
            "story": "story_engine",
            "manhwa": "manhwa_engine",
            "script": "script_engine",
            "panel": "panel_engine",
            "character": "character_engine",
            "visual": "anime_visual_engine",
            "quality": "anime_quality_engine",
            "video": "video_exporter",
            "bible": "canon_vault",
        }

    def register_hook(self, event: str, callback: Callable[[Dict[str, Any]], None]) -> None:
        """Register a lifecycle hook ('before_run', 'after_run', 'on_canon_violation')."""
        if event not in self._hooks:
            raise ValidationError(f"Unsupported OmniEngine hook event: '{event}'.")
        self._hooks[event].append(callback)

    def _emit_hook(self, event: str, payload: Dict[str, Any]) -> None:
        for cb in self._hooks.get(event, []):
            try:
                cb(payload)
            except Exception as exc:
                logger.warning(f"OmniEngine hook '{event}' error: {exc}")

    def route_task(self, task_type: str, budget_usd: Optional[float] = None) -> str:
        """Resolve a task type to its target engine/route (respecting optional budget)."""
        normalized = (task_type or "story").strip().lower()
        route = self._task_routes.get(normalized, "omni_engine")
        if budget_usd is not None and budget_usd <= 0.0:
            return "local_fallback"
        return route

    def select_provider(self, request: OmniRequest) -> str:
        """Pick an AI provider based on explicit override, budget, or default cost table."""
        if request.provider:
            return request.provider.strip().lower()
        if request.budget_usd is not None and request.budget_usd <= 0.0:
            return "local_fallback"
        if request.budget_usd is not None and request.budget_usd < 0.002:
            return "gemini"
        return "gemini"

    def estimate_cost_usd(self, text: str, provider: str) -> float:
        """Estimate token cost using a ~4-chars-per-token heuristic."""
        approx_tokens = max(1, len(text or "") // 4)
        rate = self.cost_per_1k.get(provider.lower(), 0.001)
        return round((approx_tokens / 1000.0) * rate, 6)

    def build_cache_key(self, request: OmniRequest) -> str:
        """Build a deterministic SHA-256 cache key for deduplicating requests."""
        payload = "|".join(
            [
                self.VERSION,
                request.project_id,
                request.task_type.lower(),
                request.character_age_mode or "",
                str(request.enforce_canon),
                compute_sha256(request.prompt.strip()),
            ]
        )
        return f"omni:{compute_sha256(payload)}"

    def build_plan(self, request: OmniRequest) -> List[str]:
        """Generate a deterministic execution plan for the request."""
        route = self.route_task(request.task_type, budget_usd=request.budget_usd)
        provider = self.select_provider(request)
        steps = [
            f"Validate input and route task '{request.task_type}' -> {route} ({provider})",
            "Assemble project memory, age-mode profile, and canon vault constraints",
            f"Execute generation via {route}",
            "Run canon vault guard and output quality review",
        ]
        if request.auto_improve:
            steps.append("Apply bounded self-improvement pass if needed")
        return steps

    def check_canon(self, text: str, extra_forbidden: Optional[List[str]] = None) -> List[str]:
        """Detect forbidden lore/canon terms (e.g., game systems, dungeons, unrequested names)."""
        lowered = (text or "").lower()
        terms = list(self.forbidden_terms)
        if extra_forbidden:
            terms.extend(t.lower() for t in extra_forbidden if t)

        violations: List[str] = []
        for term in terms:
            if term and term in lowered and term not in violations:
                violations.append(term)
        return violations

    def score_quality(self, text: str, canon_violations: List[str]) -> float:
        """Compute a lightweight [0.0, 1.0] quality score."""
        stripped = (text or "").strip()
        if not stripped:
            return 0.0

        score = 0.55
        if len(stripped) >= 120:
            score += 0.15
        if "\n" in stripped:
            score += 0.05
        if not canon_violations:
            score += 0.20
        else:
            score -= min(0.45, 0.15 * len(canon_violations))

        return round(max(0.0, min(1.0, score)), 3)

    def _default_execute(self, request: OmniRequest, plan: List[str]) -> Dict[str, Any]:
        """Fallback deterministic synthesis when no external AI executor is wired."""
        route = self.route_task(request.task_type, budget_usd=request.budget_usd)
        provider = self.select_provider(request)
        age_tag = f" | Mode={request.character_age_mode}" if request.character_age_mode else ""
        summary = (
            f"[{route.upper()}] Project={request.project_id}{age_tag} | "
            f"Prompt={request.prompt.strip()}"
        )
        return {
            "output": summary,
            "provider": provider,
            "metadata": {"plan_steps": len(plan), "theme": MIDNIGHT_CYAN_THEME},
        }

    def _improve_output(
        self,
        output: str,
        canon_violations: List[str],
        request: OmniRequest,
    ) -> Tuple[str, int]:
        """Apply bounded cleanup/refinement for canon violations or formatting."""
        improvements = 0
        refined = output.strip()

        if canon_violations:
            for term in canon_violations:
                idx = refined.lower().find(term)
                while idx != -1:
                    refined = refined[:idx] + "[canon-redacted]" + refined[idx + len(term) :]
                    idx = refined.lower().find(term, idx + len("[canon-redacted]"))
            improvements += 1

        if request.task_type in {"manhwa", "script", "panel"} and "\n" not in refined:
            refined = (
                f"{refined}\n\n[Panel Notes: 2-3 vertical scroll panels, clean line art, "
                f"traditional cel-shading, Midnight Cyan HUD metadata.]"
            )
            improvements += 1

        return refined, improvements

    def _record_metrics(self, result: OmniResult) -> None:
        with self._metrics_lock:
            self._metrics["total_runs"] += 1
            if result.status == "completed":
                self._metrics["completed_runs"] += 1
            elif result.status == "completed_with_warnings":
                self._metrics["warning_runs"] += 1
            else:
                self._metrics["error_runs"] += 1

            if result.cache_hit:
                self._metrics["cache_hits"] += 1

            self._metrics["total_duration_ms"] += result.duration_ms
            self._metrics["total_estimated_cost_usd"] = round(
                self._metrics["total_estimated_cost_usd"] + result.estimated_cost_usd, 6
            )

            task_counts = self._metrics["by_task_type"]
            task_counts[result.task_type] = task_counts.get(result.task_type, 0) + 1

            prov_counts = self._metrics["by_provider"]
            prov_counts[result.provider_used] = prov_counts.get(result.provider_used, 0) + 1

    def get_metrics(self) -> Dict[str, Any]:
        """Return a snapshot of runtime telemetry and cache efficiency."""
        with self._metrics_lock:
            total = self._metrics["total_runs"]
            avg_ms = round(self._metrics["total_duration_ms"] / total, 2) if total else 0.0
            hit_rate = round(self._metrics["cache_hits"] / total, 3) if total else 0.0
            return {
                **self._metrics,
                "average_duration_ms": avg_ms,
                "cache_hit_rate": hit_rate,
            }

    def run(self, request: OmniRequest) -> OmniResult:
        """Execute the full OmniEngine pipeline."""
        start = time.monotonic()

        if not request.prompt or not request.prompt.strip():
            raise ValidationError("OmniRequest prompt cannot be empty.")

        plan = self.build_plan(request)
        self._emit_hook("before_run", {"request_id": request.request_id, "task_type": request.task_type})
        logger.info(
            f"OmniEngine v{self.VERSION} starting request={request.request_id} "
            f"task={request.task_type} project={request.project_id}"
        )

        # Cache lookup
        cache_key = self.build_cache_key(request)
        if self.enable_cache and request.use_cache:
            cached = cache_manager.get(cache_key)
            if isinstance(cached, dict) and "output" in cached:
                duration_ms = int((time.monotonic() - start) * 1000)
                result = OmniResult(
                    request_id=request.request_id,
                    status=cached.get("status", "completed"),
                    output=cached["output"],
                    task_type=request.task_type,
                    provider_used=cached.get("provider_used", "cache"),
                    plan=plan,
                    canon_violations=list(cached.get("canon_violations", [])),
                    quality_score=float(cached.get("quality_score", 0.9)),
                    improvements_applied=int(cached.get("improvements_applied", 0)),
                    duration_ms=duration_ms,
                    cache_hit=True,
                    estimated_cost_usd=0.0,
                    metadata={**cached.get("metadata", {}), "cached_from": cache_key[:18]},
                )
                self._record_metrics(result)
                self._emit_hook("after_run", {"request_id": request.request_id, "cache_hit": True})
                return result

        provider_used = self.select_provider(request)
        metadata: Dict[str, Any] = {}
        output = ""
        attempts = max(1, request.max_retries + 1)

        for attempt in range(1, attempts + 1):
            try:
                executor = self._ai_executor or self._default_execute
                exec_result = executor(request, plan)
                output = str(exec_result.get("output", "")).strip()
                provider_used = str(exec_result.get("provider", provider_used))
                metadata = dict(exec_result.get("metadata", {}))
                metadata["attempt"] = attempt
                break
            except NexoraError:
                raise
            except Exception as exc:
                logger.warning(f"OmniEngine attempt {attempt}/{attempts} failed: {exc}")
                if attempt == attempts:
                    duration_ms = int((time.monotonic() - start) * 1000)
                    err_result = OmniResult(
                        request_id=request.request_id,
                        status="error",
                        output="",
                        task_type=request.task_type,
                        provider_used=provider_used,
                        plan=plan,
                        quality_score=0.0,
                        duration_ms=duration_ms,
                        metadata={"error": str(exc), "attempts": attempts},
                    )
                    self._record_metrics(err_result)
                    self._emit_hook("after_run", {"request_id": request.request_id, "status": "error"})
                    return err_result

        extra_forbidden = request.context.get("forbidden_terms")
        canon_violations = (
            self.check_canon(output, extra_forbidden=extra_forbidden)
            if request.enforce_canon
            else []
        )
        if canon_violations:
            self._emit_hook(
                "on_canon_violation",
                {"request_id": request.request_id, "violations": canon_violations},
            )

        improvements_applied = 0
        if request.auto_improve and (canon_violations or len(output) < 40):
            output, improvements_applied = self._improve_output(output, canon_violations, request)
            canon_violations = (
                self.check_canon(output, extra_forbidden=extra_forbidden)
                if request.enforce_canon
                else []
            )

        quality_score = self.score_quality(output, canon_violations)
        duration_ms = int((time.monotonic() - start) * 1000)
        status = "completed_with_warnings" if canon_violations else "completed"
        estimated_cost = self.estimate_cost_usd(output, provider_used)

        result = OmniResult(
            request_id=request.request_id,
            status=status,
            output=output,
            task_type=request.task_type,
            provider_used=provider_used,
            plan=plan,
            canon_violations=canon_violations,
            quality_score=quality_score,
            improvements_applied=improvements_applied,
            duration_ms=duration_ms,
            cache_hit=False,
            estimated_cost_usd=estimated_cost,
            metadata=metadata,
        )

        if self.enable_cache and request.use_cache and status != "error":
            cache_manager.set(
                cache_key,
                {
                    "status": status,
                    "output": output,
                    "provider_used": provider_used,
                    "canon_violations": canon_violations,
                    "quality_score": quality_score,
                    "improvements_applied": improvements_applied,
                    "metadata": metadata,
                },
                ttl=request.cache_ttl,
            )

        self._record_metrics(result)
        self._emit_hook("after_run", {"request_id": request.request_id, "status": status})
        return result

    def run_batch(self, requests: List[OmniRequest]) -> List[OmniResult]:
        """Execute a sequence of OmniRequests deterministically."""
        return [self.run(req) for req in requests]

    def stream_run(self, request: OmniRequest) -> Iterator[Dict[str, Any]]:
        """Yield lightweight stage events followed by the final OmniResult payload."""
        yield {"event": "plan_started", "request_id": request.request_id, "plan": self.build_plan(request)}
        result = self.run(request)
        yield {"event": "completed", "request_id": request.request_id, "result": result.to_dict()}


# Default shared OmniEngine instance
omni_engine = OmniEngine()
