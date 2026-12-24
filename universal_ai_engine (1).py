"""Universal AI Engine (v1.0.0) for NEXORA-AI-STUDIO.

Unified execution layer that connects ContextManager, PromptEngine,
ProviderRegistry, ProviderHealthMonitor, RetryEngine, FallbackEngine,
ResponseVerifier, and SelfCorrectionEngine—giving engines, workflows, and
UI a single canon-safe, resilient AI generation entrypoint.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ai.fallback_engine import FallbackEngine, FallbackResult, fallback_engine
from ai.prompt_engine import BuiltPrompt, PromptEngine, PromptSpec, prompt_engine
from ai.provider_health import ProviderHealthMonitor, provider_health
from ai.provider_registry import ProviderRegistry, provider_registry
from ai.response_engine import ResponseEnvelope, response_engine
from ai.response_verifier import (
    ResponseVerifier,
    VerificationPolicy,
    VerificationReport,
    response_verifier,
)
from ai.retry_engine import RetryEngine, RetryPolicy, retry_engine
from core.context_manager import ContextManager, context_manager
from core.omni_engine import DEFAULT_FORBIDDEN_CANON_TERMS, MIDNIGHT_CYAN_THEME
from core.self_correction import (
    CorrectionRequest,
    CorrectionResult,
    SelfCorrectionEngine,
    self_correction_engine,
)
from utils.exceptions import ValidationError
from utils.helpers import generate_id, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class UniversalAIRequest:
    """Unified request payload for UniversalAIEngine.generate()."""

    prompt: str
    task_type: str = "story"
    project_id: str = "the_abyssent"
    scope_key: str = "default"
    provider: Optional[str] = None
    model: Optional[str] = None
    fallback_chain: List[str] = field(default_factory=lambda: ["gemini", "openai"])
    character_age_mode: Optional[str] = None
    enforce_canon: bool = True
    forbidden_terms: List[str] = field(default_factory=list)
    memory_context: Optional[str] = None
    style_notes: Optional[str] = None
    temperature: float = 0.7
    max_output_tokens: int = 2048
    max_prompt_tokens: int = 3000
    max_retries: int = 2
    allow_local_fallback: bool = True
    auto_correct: bool = True
    max_correction_passes: int = 2
    min_chars: int = 1
    max_chars: Optional[int] = None
    context: Dict[str, Any] = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: generate_id("uai"))
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class UniversalAIResult:
    """Structured output returned by UniversalAIEngine.generate()."""

    request_id: str
    status: str  # ok | corrected | degraded | error
    text: str
    provider_used: str
    model_used: Optional[str]
    used_fallback: bool
    prompt_spec: BuiltPrompt
    envelope: ResponseEnvelope
    verification: VerificationReport
    correction: Optional[CorrectionResult] = None
    fallback_attempts: List[Dict[str, Any]] = field(default_factory=list)
    duration_ms: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "text": self.text,
            "provider_used": self.provider_used,
            "model_used": self.model_used,
            "used_fallback": self.used_fallback,
            "prompt_spec": self.prompt_spec.to_dict(),
            "envelope": self.envelope.to_dict(),
            "verification": self.verification.to_dict(),
            "correction": self.correction.to_dict() if self.correction else None,
            "fallback_attempts": list(self.fallback_attempts),
            "duration_ms": self.duration_ms,
            "metadata": dict(self.metadata),
        }


class UniversalAIEngine:
    """End-to-end AI runtime facade for NEXORA-AI-STUDIO."""

    VERSION = "1.0.0"

    def __init__(
        self,
        registry: ProviderRegistry = provider_registry,
        health: ProviderHealthMonitor = provider_health,
        prompts: PromptEngine = prompt_engine,
        retries: RetryEngine = retry_engine,
        fallbacks: FallbackEngine = fallback_engine,
        verifier: ResponseVerifier = response_verifier,
        corrector: SelfCorrectionEngine = self_correction_engine,
        contexts: ContextManager = context_manager,
    ) -> None:
        self.registry = registry
        self.health = health
        self.prompts = prompts
        self.retries = retries
        self.fallbacks = fallbacks
        self.verifier = verifier
        self.corrector = corrector
        self.contexts = contexts

    def _build_chain(self, req: UniversalAIRequest) -> List[tuple[str, Optional[str]]]:
        chain: List[tuple[str, Optional[str]]] = []
        if req.provider:
            chain.append((req.provider.strip().lower(), req.model))
        for raw in self.fallbacks.parse_chain(req.fallback_chain):
            prov, mod = raw
            if not any(existing_p == prov and existing_m == (mod or req.model) for existing_p, existing_m in chain):
                chain.append((prov, mod or (req.model if not chain else None)))
        return chain or [("gemini", req.model)]

    def generate(self, req: UniversalAIRequest) -> UniversalAIResult:
        if not req.prompt or not req.prompt.strip():
            raise ValidationError("UniversalAIRequest.prompt cannot be empty.")

        start = time.monotonic()
        snap = self.contexts.snapshot(scope_key=req.scope_key)
        age_mode = req.character_age_mode or snap.get("character_age_mode")
        enforce_canon = bool(req.enforce_canon and snap.get("enforce_canon", True))

        forbidden = list(DEFAULT_FORBIDDEN_CANON_TERMS)
        forbidden.extend(snap.get("forbidden_terms", []))
        forbidden.extend(req.forbidden_terms or [])
        forbidden = list(dict.fromkeys(t.lower() for t in forbidden if t))

        prompt_spec = PromptSpec(
            user_prompt=req.prompt,
            task_type=req.task_type,
            project_id=req.project_id or snap.get("project_id", "the_abyssent"),
            character_age_mode=age_mode,
            enforce_canon=enforce_canon,
            forbidden_terms=forbidden,
            memory_context=req.memory_context,
            style_notes=req.style_notes,
            max_prompt_tokens=req.max_prompt_tokens,
            variables=dict(req.context or {}),
        )
        built_prompt = self.prompts.build(prompt_spec)

        chain = self._build_chain(req)
        policy = RetryPolicy(max_retries=max(0, int(req.max_retries)))

        def _run_provider(prov_name: str, mod_name: Optional[str]) -> ResponseEnvelope:
            if not self.health.can_execute(prov_name):
                raise RuntimeError(f"Circuit open for provider '{prov_name}'.")
            t0 = time.monotonic()
            try:
                provider_obj = self.registry.get(prov_name)
                env = provider_obj.generate(
                    prompt=built_prompt,
                    model=mod_name,
                    temperature=req.temperature,
                    max_output_tokens=req.max_output_tokens,
                    enforce_canon=enforce_canon,
                )
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                self.health.record_success(prov_name, latency_ms=elapsed_ms)
                return env
            except Exception as exc:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                self.health.record_failure(prov_name, error=str(exc), latency_ms=elapsed_ms)
                raise

        fb_result: FallbackResult = self.fallbacks.execute(
            chain=chain,
            runner=_run_provider,
            policy=policy,
            allow_local_fallback=req.allow_local_fallback,
        )
        envelope = fb_result.envelope

        ver_policy = VerificationPolicy(
            enforce_canon=enforce_canon,
            forbidden_terms=forbidden,
            min_chars=req.min_chars,
            max_chars=req.max_chars,
            character_age_mode=age_mode,
        )
        verification = self.verifier.verify_envelope(
            envelope=envelope,
            task_type=req.task_type,
            policy=ver_policy,
            context=req.context,
        )

        final_text = envelope.text
        correction_result: Optional[CorrectionResult] = None
        if req.auto_correct and (not verification.passed or envelope.status == "warning"):
            corr_req = CorrectionRequest(
                text=final_text,
                task_type=req.task_type,
                project_id=prompt_spec.project_id,
                min_length=max(0, req.min_chars),
                max_length=req.max_chars,
                max_passes=max(1, int(req.max_correction_passes)),
                enforce_canon=enforce_canon,
                extra_forbidden_terms=forbidden,
                context=dict(req.context or {}),
            )
            correction_result = self.corrector.audit_and_fix(corr_req)
            final_text = correction_result.final_text
            verification = self.verifier.verify_text(
                text=final_text,
                task_type=req.task_type,
                policy=ver_policy,
                context=req.context,
                provider=fb_result.provider_used,
                model=fb_result.model_used,
            )

        if correction_result and correction_result.status == "corrected":
            status = "corrected"
        elif fb_result.used_fallback or not verification.passed:
            status = "degraded"
        else:
            status = "ok"

        duration_ms = int((time.monotonic() - start) * 1000)
        logger.info(
            f"UniversalAIEngine request={req.request_id} status={status} "
            f"provider={fb_result.provider_used} fallback={fb_result.used_fallback}"
        )

        return UniversalAIResult(
            request_id=req.request_id,
            status=status,
            text=final_text,
            provider_used=fb_result.provider_used,
            model_used=fb_result.model_used,
            used_fallback=fb_result.used_fallback,
            prompt_spec=built_prompt,
            envelope=envelope,
            verification=verification,
            correction=correction_result,
            fallback_attempts=[a.to_dict() for a in fb_result.attempts],
            duration_ms=duration_ms,
            metadata={
                "project_id": prompt_spec.project_id,
                "task_type": req.task_type,
                "character_age_mode": age_mode,
                "theme": dict(MIDNIGHT_CYAN_THEME),
            },
        )


universal_ai_engine = UniversalAIEngine()
