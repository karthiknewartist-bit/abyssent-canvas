"""Fallback Engine (v1.0.0) for NEXORA-AI-STUDIO.

Executes ordered provider/model fallback chains integrated with RetryEngine
and ModelRouter health/circuit-breaker telemetry, plus deterministic local
fallback synthesis when all remote AI providers fail or are unavailable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from core.model_router import ModelRouter, RoutingDecision, model_router
from ai.retry_engine import RetryEngine, RetryPolicy, retry_engine
from utils.exceptions import ValidationError
from utils.helpers import generate_id, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)

ProviderCallable = Callable[[str, str, Dict[str, Any]], Any]


@dataclass
class FallbackCandidate:
    """Single provider/model entry in a fallback chain."""

    provider: str
    model: str
    cost_per_1k: float = 0.001
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "cost_per_1k": self.cost_per_1k,
            "metadata": dict(self.metadata),
        }


@dataclass
class FallbackAttempt:
    """Record of trying one candidate in the fallback chain."""

    provider: str
    model: str
    status: str  # success | failed | skipped_unhealthy
    attempts_used: int = 0
    duration_ms: int = 0
    error: Optional[str] = None
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "status": self.status,
            "attempts_used": self.attempts_used,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "timestamp": self.timestamp,
        }


@dataclass
class FallbackResult:
    """Aggregated outcome of FallbackEngine.execute()."""

    request_id: str
    status: str  # completed | fallback_completed | local_fallback | failed
    output: Any
    provider_used: str
    model_used: str
    used_fallback: bool
    attempts: List[FallbackAttempt] = field(default_factory=list)
    duration_ms: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "output": self.output,
            "provider_used": self.provider_used,
            "model_used": self.model_used,
            "used_fallback": self.used_fallback,
            "attempts": [a.to_dict() for a in self.attempts],
            "duration_ms": self.duration_ms,
            "metadata": dict(self.metadata),
        }


class FallbackEngine:
    """Resilient provider fallback runner with retry, router health, and local guard."""

    VERSION = "1.0.0"

    def __init__(
        self,
        router: ModelRouter = model_router,
        retrier: RetryEngine = retry_engine,
        local_synthesizer: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> None:
        self.router = router
        self.retrier = retrier
        self._executors: Dict[str, ProviderCallable] = {}
        self._local_synthesizer = local_synthesizer or self._default_local_synthesis

    def register_executor(self, provider: str, executor: ProviderCallable) -> None:
        """Register a callable(provider, model, payload) -> output for a provider."""
        key = (provider or "").strip().lower()
        if not key:
            raise ValidationError("Provider name cannot be empty.")
        if not callable(executor):
            raise ValidationError("Provider executor must be callable.")
        self._executors[key] = executor

    @staticmethod
    def _default_local_synthesis(payload: Dict[str, Any]) -> str:
        prompt = str(payload.get("prompt", "")).strip()
        task_type = str(payload.get("task_type", "story")).strip()
        project_id = str(payload.get("project_id", "the_abyssent")).strip()
        return (
            f"[LOCAL_FALLBACK | {project_id} | {task_type}] "
            f"Offline draft generated for: {prompt[:240]}"
        )

    @staticmethod
    def parse_candidate_tag(tag: str) -> Optional[FallbackCandidate]:
        """Parse 'provider:model' strings emitted by ModelRouter fallbacks."""
        if not tag or ":" not in tag:
            return None
        provider, model = tag.split(":", 1)
        provider = provider.strip().lower()
        model = model.strip()
        if not provider or not model:
            return None
        return FallbackCandidate(provider=provider, model=model)

    def build_chain(
        self,
        decision: RoutingDecision,
        extra_candidates: Optional[List[FallbackCandidate]] = None,
    ) -> List[FallbackCandidate]:
        """Construct deduplicated ordered FallbackCandidate list from a RoutingDecision."""
        chain: List[FallbackCandidate] = [
            FallbackCandidate(
                provider=decision.provider,
                model=decision.model,
                cost_per_1k=decision.estimated_cost_per_1k,
            )
        ]
        seen = {(decision.provider, decision.model)}

        for tag in decision.fallbacks:
            cand = self.parse_candidate_tag(tag)
            if cand and (cand.provider, cand.model) not in seen:
                chain.append(cand)
                seen.add((cand.provider, cand.model))

        for cand in (extra_candidates or []):
            if (cand.provider, cand.model) not in seen:
                chain.append(cand)
                seen.add((cand.provider, cand.model))

        if ("local_fallback", "local-template-v1") not in seen:
            chain.append(FallbackCandidate(provider="local_fallback", model="local-template-v1"))

        return chain

    def execute(
        self,
        payload: Dict[str, Any],
        task_type: str = "story",
        preferred_provider: Optional[str] = None,
        preferred_model: Optional[str] = None,
        retry_policy: Optional[RetryPolicy] = None,
        extra_candidates: Optional[List[FallbackCandidate]] = None,
        allow_local_fallback: bool = True,
    ) -> FallbackResult:
        """Route, retry, and fall back across providers until one succeeds."""
        start = time.monotonic()
        request_id = generate_id("fb")
        enriched_payload = {**dict(payload or {}), "task_type": task_type}

        decision = self.router.route(
            task_type=task_type,
            preferred_provider=preferred_provider,
            preferred_model=preferred_model,
            require_vision=task_type in {"visual", "quality", "video"},
        )
        chain = self.build_chain(decision, extra_candidates=extra_candidates)

        attempts: List[FallbackAttempt] = []
        active_policy = retry_policy or RetryPolicy(max_attempts=2, base_delay_seconds=0.25)

        for idx, cand in enumerate(chain):
            if cand.provider == "local_fallback":
                if not allow_local_fallback:
                    continue
                local_start = time.monotonic()
                local_out = self._local_synthesizer(enriched_payload)
                elapsed = int((time.monotonic() - local_start) * 1000)
                attempts.append(
                    FallbackAttempt(
                        provider=cand.provider,
                        model=cand.model,
                        status="success",
                        attempts_used=1,
                        duration_ms=elapsed,
                    )
                )
                total_ms = int((time.monotonic() - start) * 1000)
                return FallbackResult(
                    request_id=request_id,
                    status="local_fallback",
                    output=local_out,
                    provider_used=cand.provider,
                    model_used=cand.model,
                    used_fallback=idx > 0,
                    attempts=attempts,
                    duration_ms=total_ms,
                    metadata={"routing_reason": decision.reason},
                )

            if not self.router.is_provider_available(cand.provider):
                attempts.append(
                    FallbackAttempt(
                        provider=cand.provider,
                        model=cand.model,
                        status="skipped_unhealthy",
                        error="circuit_breaker_open",
                    )
                )
                continue

            executor = self._executors.get(cand.provider)
            if executor is None:
                attempts.append(
                    FallbackAttempt(
                        provider=cand.provider,
                        model=cand.model,
                        status="failed",
                        error=f"no_executor_registered:{cand.provider}",
                    )
                )
                continue

            cand_start = time.monotonic()
            outcome = self.retrier.execute_with_outcome(
                fn=lambda p=cand.provider, m=cand.model: executor(p, m, enriched_payload),
                policy=active_policy,
                operation_name=f"{cand.provider}:{cand.model}",
            )
            elapsed = int((time.monotonic() - cand_start) * 1000)

            if outcome.succeeded:
                self.router.record_success(cand.provider, latency_ms=float(elapsed))
                attempts.append(
                    FallbackAttempt(
                        provider=cand.provider,
                        model=cand.model,
                        status="success",
                        attempts_used=outcome.attempts_used,
                        duration_ms=elapsed,
                    )
                )
                total_ms = int((time.monotonic() - start) * 1000)
                used_fb = idx > 0
                return FallbackResult(
                    request_id=request_id,
                    status="fallback_completed" if used_fb else "completed",
                    output=outcome.value,
                    provider_used=cand.provider,
                    model_used=cand.model,
                    used_fallback=used_fb,
                    attempts=attempts,
                    duration_ms=total_ms,
                    metadata={"routing_reason": decision.reason},
                )

            self.router.record_failure(cand.provider, error=outcome.error)
            attempts.append(
                FallbackAttempt(
                    provider=cand.provider,
                    model=cand.model,
                    status="failed",
                    attempts_used=outcome.attempts_used,
                    duration_ms=elapsed,
                    error=outcome.error,
                )
            )
            logger.warning(
                f"FallbackEngine candidate {cand.provider}:{cand.model} failed: {outcome.error}"
            )

        total_ms = int((time.monotonic() - start) * 1000)
        return FallbackResult(
            request_id=request_id,
            status="failed",
            output=None,
            provider_used="none",
            model_used="none",
            used_fallback=True,
            attempts=attempts,
            duration_ms=total_ms,
            metadata={"routing_reason": decision.reason},
        )


# Default shared FallbackEngine instance
fallback_engine = FallbackEngine()
