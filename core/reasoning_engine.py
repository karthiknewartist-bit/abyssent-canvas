"""Reasoning Engine (v1.0.0) for NEXORA-AI-STUDIO.

Provides structured multi-step reasoning modes (chain-of-thought summary,
deductive/political thriller analysis, canon-guarded hypothesis testing,
confidence scoring, and OmniEngine integration) for THE ABYSSENT and
manhwa/story workflows.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from core.omni_engine import OmniEngine, OmniRequest, omni_engine
from utils.exceptions import ValidationError
from utils.helpers import generate_id, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)

REASONING_MODES = (
    "deductive",
    "political_thriller",
    "canon_audit",
    "causal_chain",
    "tradeoff",
)


@dataclass
class ReasoningStep:
    """Single structured step in a reasoning trace."""

    index: int
    title: str
    premise: str
    inference: str
    confidence: float = 0.8

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "title": self.title,
            "premise": self.premise,
            "inference": self.inference,
            "confidence": round(max(0.0, min(1.0, self.confidence)), 3),
        }


@dataclass
class ReasoningRequest:
    """Normalized request for ReasoningEngine."""

    question: str
    mode: str = "deductive"
    project_id: str = "the_abyssent"
    facts: List[str] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    character_age_mode: Optional[str] = None
    enforce_canon: bool = True
    max_steps: int = 5
    provider: Optional[str] = None
    request_id: str = field(default_factory=lambda: generate_id("rsn"))
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class ReasoningResult:
    """Structured output returned by ReasoningEngine."""

    request_id: str
    status: str
    mode: str
    conclusion: str
    steps: List[ReasoningStep] = field(default_factory=list)
    canon_violations: List[str] = field(default_factory=list)
    confidence_score: float = 0.0
    duration_ms: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "mode": self.mode,
            "conclusion": self.conclusion,
            "steps": [s.to_dict() for s in self.steps],
            "canon_violations": list(self.canon_violations),
            "confidence_score": self.confidence_score,
            "duration_ms": self.duration_ms,
            "metadata": dict(self.metadata),
        }


class ReasoningEngine:
    """Structured reasoning engine with canon checks and optional OmniEngine synthesis."""

    VERSION = "1.0.0"

    def __init__(
        self,
        engine: OmniEngine = omni_engine,
        ai_synthesizer: Optional[Callable[[ReasoningRequest, List[ReasoningStep]], str]] = None,
    ) -> None:
        self.engine = engine
        self._ai_synthesizer = ai_synthesizer

    @staticmethod
    def validate_mode(mode: str) -> str:
        normalized = (mode or "deductive").strip().lower()
        if normalized not in REASONING_MODES:
            raise ValidationError(
                f"Unsupported reasoning mode '{mode}'.",
                details={"allowed": list(REASONING_MODES)},
            )
        return normalized

    def build_steps(self, request: ReasoningRequest) -> List[ReasoningStep]:
        """Build deterministic reasoning steps tailored to the requested mode."""
        mode = self.validate_mode(request.mode)
        max_steps = max(2, min(10, int(request.max_steps)))
        facts_text = "; ".join(request.facts) if request.facts else "No explicit external facts supplied."
        constraints_text = (
            "; ".join(request.constraints)
            if request.constraints
            else "Maintain THE ABYSSENT dark-fantasy political canon."
        )

        templates: Dict[str, List[tuple[str, str, str, float]]] = {
            "deductive": [
                ("Frame Question", request.question, "Isolate core claim and scope.", 0.9),
                ("Verify Premises", facts_text, "Filter out unverified assumptions.", 0.82),
                ("Apply Constraints", constraints_text, "Discard paths that break lore/rules.", 0.86),
                ("Synthesize Implication", "Combine premises + constraints", "Derive primary conclusion.", 0.84),
            ],
            "political_thriller": [
                ("Actor & Faction Mapping", request.question, "Identify incentives, leverage, and silence.", 0.85),
                ("Information Asymmetry", facts_text, "Separate public narrative from hidden motive.", 0.80),
                ("Escalation Constraints", constraints_text, "Assess retaliation cost and treaty limits.", 0.83),
                ("Power Shift Forecast", "Evaluate second-order fallout", "Predict who gains/loses control.", 0.78),
            ],
            "canon_audit": [
                ("Claim Extraction", request.question, "List lore assertions and timeline hooks.", 0.92),
                ("Forbidden Term Scan", facts_text, "Flag game systems, dungeons, or off-canon names.", 0.90),
                ("Rule Alignment", constraints_text, "Verify consistency with established factions.", 0.88),
                ("Verdict", "Reconcile discrepancies", "Mark pass, warning, or rewrite required.", 0.89),
            ],
            "causal_chain": [
                ("Trigger Event", request.question, "Pinpoint initial catalyst.", 0.88),
                ("Immediate Effect", facts_text, "Trace direct reaction.", 0.84),
                ("Secondary Ripple", constraints_text, "Track delayed structural consequences.", 0.79),
                ("Stabilization State", "Project equilibrium", "Identify turning point.", 0.76),
            ],
            "tradeoff": [
                ("Options Definition", request.question, "Contrast primary and alternative paths.", 0.87),
                ("Fact Anchoring", facts_text, "Weight evidence per option.", 0.82),
                ("Risk & Cost Bounds", constraints_text, "Score downside exposure and reversibility.", 0.84),
                ("Optimal Selection", "Balance upside vs. fragility", "Recommend actionable choice.", 0.83),
            ],
        }

        raw_steps = templates[mode][:max_steps]
        steps: List[ReasoningStep] = []
        for idx, (title, premise, inference, conf) in enumerate(raw_steps, start=1):
            steps.append(
                ReasoningStep(
                    index=idx,
                    title=title,
                    premise=premise,
                    inference=inference,
                    confidence=conf,
                )
            )
        return steps

    def reason(
        self,
        request: ReasoningRequest,
        use_omni: bool = False,
    ) -> ReasoningResult:
        """Execute structured reasoning and return a canon-checked ReasoningResult."""
        start = time.monotonic()

        if not request.question or not request.question.strip():
            raise ValidationError("ReasoningRequest question cannot be empty.")

        mode = self.validate_mode(request.mode)
        steps = self.build_steps(request)

        if self._ai_synthesizer is not None:
            conclusion = str(self._ai_synthesizer(request, steps)).strip()
            provider_used = request.provider or "custom_synthesizer"
        elif use_omni:
            prompt = (
                f"Mode={mode}
Question={request.question.strip()}
"
                f"Facts={request.facts}
Constraints={request.constraints}
"
                "Provide a concise, canon-safe conclusion."
            )
            omni_res = self.engine.run(
                OmniRequest(
                    prompt=prompt,
                    task_type="story",
                    project_id=request.project_id,
                    provider=request.provider,
                    enforce_canon=request.enforce_canon,
                    character_age_mode=request.character_age_mode,
                )
            )
            conclusion = omni_res.output
            provider_used = omni_res.provider_used
        else:
            conclusion = (
                f"[{mode.upper()}] For '{request.question.strip()}', "
                f"the most consistent path is: {steps[-1].inference}"
            )
            provider_used = "local_reasoning"

        canon_violations = (
            self.engine.check_canon(
                " ".join([request.question, conclusion, *request.facts, *request.constraints])
            )
            if request.enforce_canon
            else []
        )

        avg_conf = (
            sum(s.confidence for s in steps) / len(steps) if steps else 0.0
        )
        if canon_violations:
            avg_conf = max(0.0, avg_conf - 0.15 * len(canon_violations))

        duration_ms = int((time.monotonic() - start) * 1000)
        status = "completed_with_warnings" if canon_violations else "completed"

        return ReasoningResult(
            request_id=request.request_id,
            status=status,
            mode=mode,
            conclusion=conclusion,
            steps=steps,
            canon_violations=canon_violations,
            confidence_score=round(avg_conf, 3),
            duration_ms=duration_ms,
            metadata={
                "project_id": request.project_id,
                "provider_used": provider_used,
                "character_age_mode": request.character_age_mode,
            },
        )


# Default shared ReasoningEngine instance
reasoning_engine = ReasoningEngine()
