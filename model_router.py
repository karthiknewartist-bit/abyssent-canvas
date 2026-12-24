"""Model Router (v1.0.0) for NEXORA-AI-STUDIO.

Routes AI requests across Gemini, OpenAI, and local fallback providers based on
task type, capability requirements, health/circuit-breaker state, latency,
and cost/budget constraints.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from utils.exceptions import ConfigurationError, ValidationError
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ModelSpec:
    """Metadata describing a registered AI model."""

    name: str
    provider: str
    capabilities: List[str] = field(default_factory=lambda: ["text"])
    cost_per_1k_tokens: float = 0.001
    max_tokens: int = 8192
    priority: int = 50
    enabled: bool = True
    latency_weight: float = 1.0


@dataclass
class ProviderHealth:
    """Tracks circuit-breaker state and recent telemetry for a provider."""

    provider: str
    healthy: bool = True
    consecutive_failures: int = 0
    total_requests: int = 0
    total_failures: int = 0
    avg_latency_ms: float = 0.0
    cooldown_until: float = 0.0


@dataclass
class RoutingDecision:
    """Structured result returned by ModelRouter.route()."""

    provider: str
    model: str
    reason: str
    fallbacks: List[str] = field(default_factory=list)
    estimated_cost_per_1k: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "reason": self.reason,
            "fallbacks": list(self.fallbacks),
            "estimated_cost_per_1k": self.estimated_cost_per_1k,
            "metadata": dict(self.metadata),
        }


DEFAULT_MODEL_SPECS: List[ModelSpec] = [
    ModelSpec(
        name="gemini-2.5-flash",
        provider="gemini",
        capabilities=["text", "story", "manhwa", "script", "panel", "vision", "fast"],
        cost_per_1k_tokens=0.0005,
        max_tokens=16384,
        priority=10,
        enabled=True,
    ),
    ModelSpec(
        name="gemini-2.5-pro",
        provider="gemini",
        capabilities=["text", "reasoning", "bible", "canon", "story", "vision"],
        cost_per_1k_tokens=0.0015,
        max_tokens=32768,
        priority=25,
        enabled=True,
    ),
    ModelSpec(
        name="gpt-4o-mini",
        provider="openai",
        capabilities=["text", "story", "script", "panel", "fast"],
        cost_per_1k_tokens=0.0006,
        max_tokens=16384,
        priority=35,
        enabled=True,
    ),
    ModelSpec(
        name="gpt-4o",
        provider="openai",
        capabilities=["text", "reasoning", "story", "manhwa", "vision"],
        cost_per_1k_tokens=0.0025,
        max_tokens=16384,
        priority=55,
        enabled=True,
    ),
    ModelSpec(
        name="local-template-v1",
        provider="local_fallback",
        capabilities=["text", "story", "manhwa", "script", "panel", "offline"],
        cost_per_1k_tokens=0.0,
        max_tokens=4096,
        priority=999,
        enabled=True,
    ),
]


class ModelRouter:
    """Capability-, budget-, and health-aware model router for NEXORA-AI-STUDIO."""

    VERSION = "1.0.0"

    TASK_CAPABILITY_MAP: Dict[str, str] = {
        "story": "story",
        "manhwa": "manhwa",
        "script": "script",
        "panel": "panel",
        "character": "story",
        "bible": "canon",
        "reasoning": "reasoning",
        "visual": "vision",
        "quality": "vision",
        "video": "vision",
    }

    def __init__(
        self,
        specs: Optional[List[ModelSpec]] = None,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        strategy: str = "balanced",
    ) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(1.0, float(cooldown_seconds))
        self.strategy = self._validate_strategy(strategy)

        self._lock = threading.RLock()
        self._models: Dict[str, ModelSpec] = {}
        self._health: Dict[str, ProviderHealth] = {}

        for spec in (specs or DEFAULT_MODEL_SPECS):
            self.register_model(spec)

    @staticmethod
    def _validate_strategy(strategy: str) -> str:
        normalized = (strategy or "balanced").strip().lower()
        allowed = {"balanced", "cost", "quality", "latency"}
        if normalized not in allowed:
            raise ValidationError(
                f"Invalid routing strategy '{strategy}'.",
                details={"allowed": sorted(allowed)},
            )
        return normalized

    def register_model(self, spec: ModelSpec) -> None:
        """Register or replace a model specification and initialize provider health."""
        with self._lock:
            self._models[spec.name] = spec
            if spec.provider not in self._health:
                self._health[spec.provider] = ProviderHealth(provider=spec.provider)

    def set_model_enabled(self, model_name: str, enabled: bool) -> None:
        """Enable or disable a registered model."""
        with self._lock:
            spec = self._models.get(model_name)
            if spec is None:
                raise ConfigurationError(f"Unknown model '{model_name}'.")
            spec.enabled = bool(enabled)

    def is_provider_available(self, provider: str) -> bool:
        """Check whether a provider is currently healthy (respecting cooldown)."""
        with self._lock:
            health = self._health.get(provider)
            if health is None:
                return True
            if not health.healthy and time.monotonic() >= health.cooldown_until:
                health.healthy = True
                health.consecutive_failures = 0
                logger.info(f"ModelRouter cooldown expired; marking provider '{provider}' healthy.")
            return health.healthy

    def record_success(self, provider: str, latency_ms: float = 0.0) -> None:
        """Record a successful provider call and update rolling latency."""
        with self._lock:
            health = self._health.setdefault(provider, ProviderHealth(provider=provider))
            health.healthy = True
            health.consecutive_failures = 0
            health.total_requests += 1
            if latency_ms > 0:
                if health.avg_latency_ms == 0.0:
                    health.avg_latency_ms = float(latency_ms)
                else:
                    health.avg_latency_ms = round(
                        (health.avg_latency_ms * 0.8) + (float(latency_ms) * 0.2), 2
                    )

    def record_failure(self, provider: str, error: Optional[str] = None) -> None:
        """Record a failed provider call and trip circuit breaker if threshold reached."""
        with self._lock:
            health = self._health.setdefault(provider, ProviderHealth(provider=provider))
            health.total_requests += 1
            health.total_failures += 1
            health.consecutive_failures += 1
            if health.consecutive_failures >= self.failure_threshold:
                health.healthy = False
                health.cooldown_until = time.monotonic() + self.cooldown_seconds
                logger.warning(
                    f"ModelRouter circuit opened for provider '{provider}' "
                    f"for {self.cooldown_seconds}s ({error or 'failures'})."
                )

    def _score_model(
        self,
        spec: ModelSpec,
        required_capability: str,
        strategy: str,
    ) -> float:
        cap_bonus = 0.0
        if required_capability in spec.capabilities:
            cap_bonus = -25.0
        elif "text" in spec.capabilities:
            cap_bonus = -5.0

        health = self._health.get(spec.provider)
        latency_ms = health.avg_latency_ms if health else 0.0

        if strategy == "cost":
            return spec.cost_per_1k_tokens * 1000.0 + spec.priority * 0.1 + cap_bonus
        if strategy == "quality":
            return -spec.max_tokens * 0.0001 + spec.priority * 0.2 + cap_bonus
        if strategy == "latency":
            return latency_ms * spec.latency_weight + spec.priority * 0.2 + cap_bonus
        # balanced
        return (
            spec.priority
            + (spec.cost_per_1k_tokens * 400.0)
            + (latency_ms * 0.02 * spec.latency_weight)
            + cap_bonus
        )

    def route(
        self,
        task_type: str = "story",
        preferred_provider: Optional[str] = None,
        preferred_model: Optional[str] = None,
        budget_per_1k: Optional[float] = None,
        strategy: Optional[str] = None,
        require_vision: bool = False,
    ) -> RoutingDecision:
        """Select the best provider/model and ordered fallback chain."""
        active_strategy = self._validate_strategy(strategy or self.strategy)
        normalized_task = (task_type or "story").strip().lower()
        required_cap = "vision" if require_vision else self.TASK_CAPABILITY_MAP.get(normalized_task, "text")

        with self._lock:
            # Explicit model override
            if preferred_model and preferred_model in self._models:
                spec = self._models[preferred_model]
                if spec.enabled and self.is_provider_available(spec.provider):
                    fallbacks = self._build_fallbacks(exclude_model=spec.name, required_cap=required_cap)
                    return RoutingDecision(
                        provider=spec.provider,
                        model=spec.name,
                        reason="explicit_model_override",
                        fallbacks=fallbacks,
                        estimated_cost_per_1k=spec.cost_per_1k_tokens,
                        metadata={"strategy": active_strategy, "capability": required_cap},
                    )

            candidates: List[ModelSpec] = []
            for spec in self._models.values():
                if not spec.enabled:
                    continue
                if not self.is_provider_available(spec.provider):
                    continue
                if preferred_provider and spec.provider != preferred_provider.strip().lower():
                    continue
                if require_vision and "vision" not in spec.capabilities:
                    continue
                if budget_per_1k is not None and spec.cost_per_1k_tokens > budget_per_1k:
                    continue
                candidates.append(spec)

            # Relax preferred_provider/budget constraints if nothing matched
            if not candidates:
                candidates = [
                    spec
                    for spec in self._models.values()
                    if spec.enabled and self.is_provider_available(spec.provider)
                ]

            if not candidates:
                return RoutingDecision(
                    provider="local_fallback",
                    model="local-template-v1",
                    reason="all_providers_unavailable",
                    fallbacks=[],
                    estimated_cost_per_1k=0.0,
                    metadata={"strategy": active_strategy, "capability": required_cap},
                )

            ranked = sorted(
                candidates,
                key=lambda s: self._score_model(s, required_cap, active_strategy),
            )
            chosen = ranked[0]
            fallbacks = [f"{s.provider}:{s.name}" for s in ranked[1:4]]
            if chosen.provider != "local_fallback":
                fallback_tag = "local_fallback:local-template-v1"
                if fallback_tag not in fallbacks:
                    fallbacks.append(fallback_tag)

            reason = (
                f"preferred_provider:{preferred_provider}"
                if preferred_provider and chosen.provider == preferred_provider.strip().lower()
                else f"strategy:{active_strategy}"
            )

            return RoutingDecision(
                provider=chosen.provider,
                model=chosen.name,
                reason=reason,
                fallbacks=fallbacks,
                estimated_cost_per_1k=chosen.cost_per_1k_tokens,
                metadata={
                    "strategy": active_strategy,
                    "capability": required_cap,
                    "candidates_evaluated": len(candidates),
                },
            )

    def _build_fallbacks(self, exclude_model: str, required_cap: str) -> List[str]:
        others = [
            spec
            for spec in self._models.values()
            if spec.enabled and spec.name != exclude_model and self.is_provider_available(spec.provider)
        ]
        ranked = sorted(others, key=lambda s: self._score_model(s, required_cap, self.strategy))
        return [f"{s.provider}:{s.name}" for s in ranked[:3]]

    def health_report(self) -> Dict[str, Dict[str, Any]]:
        """Return health and telemetry snapshot for all tracked providers."""
        with self._lock:
            now = time.monotonic()
            report: Dict[str, Dict[str, Any]] = {}
            for provider, h in self._health.items():
                cooldown_rem = max(0.0, round(h.cooldown_until - now, 1)) if not h.healthy else 0.0
                report[provider] = {
                    "healthy": h.healthy,
                    "consecutive_failures": h.consecutive_failures,
                    "total_requests": h.total_requests,
                    "total_failures": h.total_failures,
                    "avg_latency_ms": h.avg_latency_ms,
                    "cooldown_remaining_s": cooldown_rem,
                }
            return report


# Default shared ModelRouter instance
model_router = ModelRouter()
