"""Self-Correction Engine (v1.0.0) for NEXORA-AI-STUDIO.

Inspects generated outputs against canon rules (THE ABYSSENT), structural/formatting
requirements, quality thresholds, and optional custom validators; applies bounded
iterative fixes (redaction, normalization, regeneration hooks) and records an
audit trail of every correction pass.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from core.omni_engine import DEFAULT_FORBIDDEN_CANON_TERMS, OmniEngine, omni_engine
from utils.exceptions import ValidationError
from utils.helpers import generate_id, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)

CustomValidator = Callable[[str, Dict[str, Any]], List[str]]
RepairCallback = Callable[[str, List[str], Dict[str, Any]], str]


@dataclass
class CorrectionIssue:
    """Single issue detected during output auditing."""

    category: str  # canon | formatting | length | safety | custom
    severity: str  # low | medium | high
    message: str
    span: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "severity": self.severity,
            "message": self.message,
            "span": self.span,
        }


@dataclass
class CorrectionPass:
    """Record of one audit-and-repair iteration."""

    pass_number: int
    issues_found: List[CorrectionIssue]
    actions_taken: List[str]
    quality_before: float
    quality_after: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pass_number": self.pass_number,
            "issues_found": [i.to_dict() for i in self.issues_found],
            "actions_taken": list(self.actions_taken),
            "quality_before": self.quality_before,
            "quality_after": self.quality_after,
        }


@dataclass
class CorrectionRequest:
    """Input payload for SelfCorrectionEngine.audit_and_fix()."""

    text: str
    task_type: str = "story"
    project_id: str = "the_abyssent"
    min_length: int = 40
    max_length: Optional[int] = None
    target_quality: float = 0.80
    max_passes: int = 2
    enforce_canon: bool = True
    extra_forbidden_terms: List[str] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: generate_id("corr"))
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class CorrectionResult:
    """Outcome of running bounded self-correction on text."""

    request_id: str
    status: str  # clean | corrected | unresolved
    original_text: str
    final_text: str
    passed: bool
    quality_score: float
    issues: List[CorrectionIssue] = field(default_factory=list)
    passes: List[CorrectionPass] = field(default_factory=list)
    duration_ms: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "original_text": self.original_text,
            "final_text": self.final_text,
            "passed": self.passed,
            "quality_score": self.quality_score,
            "issues": [i.to_dict() for i in self.issues],
            "passes": [p.to_dict() for p in self.passes],
            "duration_ms": self.duration_ms,
            "metadata": dict(self.metadata),
        }


class SelfCorrectionEngine:
    """Bounded audit-and-repair engine for NEXORA-AI-STUDIO outputs."""

    VERSION = "1.0.0"

    def __init__(
        self,
        engine: OmniEngine = omni_engine,
        forbidden_terms: Optional[List[str]] = None,
        repair_callback: Optional[RepairCallback] = None,
    ) -> None:
        self.engine = engine
        base_terms = forbidden_terms if forbidden_terms is not None else list(DEFAULT_FORBIDDEN_CANON_TERMS)
        self.forbidden_terms: List[str] = [t.lower() for t in base_terms if t]
        self._repair_callback = repair_callback
        self._validators: List[CustomValidator] = []

    def register_validator(self, validator: CustomValidator) -> None:
        """Register a custom validator(text, context) -> list of issue messages."""
        if not callable(validator):
            raise ValidationError("Validator must be callable.")
        self._validators.append(validator)

    def audit(self, request: CorrectionRequest, text: str) -> List[CorrectionIssue]:
        """Detect canon violations, formatting gaps, length bounds, and custom issues."""
        issues: List[CorrectionIssue] = []
        content = text or ""

        if not content.strip():
            issues.append(
                CorrectionIssue(
                    category="length",
                    severity="high",
                    message="Output is empty.",
                )
            )
            return issues

        if request.enforce_canon:
            terms = list(self.forbidden_terms)
            terms.extend(t.lower() for t in request.extra_forbidden_terms if t)
            lowered = content.lower()
            for term in dict.fromkeys(terms):
                if term and term in lowered:
                    issues.append(
                        CorrectionIssue(
                            category="canon",
                            severity="high",
                            message=f"Forbidden canon term detected: '{term}'.",
                            span=term,
                        )
                    )

        if request.min_length > 0 and len(content.strip()) < request.min_length:
            issues.append(
                CorrectionIssue(
                    category="length",
                    severity="medium",
                    message=f"Output length ({len(content.strip())}) is below minimum ({request.min_length}).",
                )
            )

        if request.max_length is not None and len(content) > request.max_length:
            issues.append(
                CorrectionIssue(
                    category="length",
                    severity="medium",
                    message=f"Output length ({len(content)}) exceeds maximum ({request.max_length}).",
                )
            )

        if request.task_type in {"manhwa", "script", "panel"} and "\n" not in content.strip():
            issues.append(
                CorrectionIssue(
                    category="formatting",
                    severity="low",
                    message="Manhwa/script/panel output lacks multi-line structure.",
                )
            )

        if "\r\n" in content or re.search(r"\n{4,}", content):
            issues.append(
                CorrectionIssue(
                    category="formatting",
                    severity="low",
                    message="Excessive blank lines or CRLF endings detected.",
                )
            )

        for validator in self._validators:
            try:
                custom_msgs = validator(content, request.context) or []
                for msg in custom_msgs:
                    issues.append(
                        CorrectionIssue(
                            category="custom",
                            severity="medium",
                            message=str(msg),
                        )
                    )
            except Exception as exc:
                logger.warning(f"Custom validator error: {exc}")

        return issues

    def estimate_quality(self, text: str, issues: List[CorrectionIssue]) -> float:
        """Compute a bounded [0.0, 1.0] quality estimate."""
        if not (text or "").strip():
            return 0.0
        score = 0.90
        for issue in issues:
            if issue.severity == "high":
                score -= 0.25
            elif issue.severity == "medium":
                score -= 0.12
            else:
                score -= 0.05
        if len(text.strip()) >= 120 and "\n" in text:
            score += 0.05
        return round(max(0.0, min(1.0, score)), 3)

    def _repair_pass(
        self,
        request: CorrectionRequest,
        text: str,
        issues: List[CorrectionIssue],
    ) -> tuple[str, List[str]]:
        actions: List[str] = []
        current = text

        # 1. Normalize line endings and excessive blank lines
        cleaned = current.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = re.sub(r"\n{4,}", "\n\n\n", cleaned)
        if cleaned != current:
            current = cleaned
            actions.append("normalized_newlines")

        # 2. Redact forbidden canon terms
        canon_spans = [i.span for i in issues if i.category == "canon" and i.span]
        if canon_spans:
            for term in dict.fromkeys(canon_spans):
                pattern = re.compile(re.escape(term), re.IGNORECASE)
                if pattern.search(current):
                    current = pattern.sub("[canon-redacted]", current)
            actions.append("redacted_canon_terms")

        # 3. Trim over-long outputs cleanly
        if request.max_length is not None and len(current) > request.max_length:
            cut = max(0, request.max_length - 3)
            current = current[:cut].rstrip() + "..."
            actions.append("truncated_to_max_length")

        # 4. Add structural notes for manhwa/script/panel if single-line
        if request.task_type in {"manhwa", "script", "panel"} and "\n" not in current.strip():
            current = (
                f"{current.strip()}\n\n"
                "[Panel Notes: Vertical scroll pacing, clean line art, cel-shaded lighting.]"
            )
            actions.append("added_panel_structure")

        # 5. Optional external repair callback for remaining issues
        remaining_issues = self.audit(request, current)
        if remaining_issues and self._repair_callback is not None:
            try:
                repaired = self._repair_callback(
                    current,
                    [i.message for i in remaining_issues],
                    request.context,
                )
                if isinstance(repaired, str) and repaired.strip():
                    current = repaired.strip()
                    actions.append("external_repair_callback")
            except Exception as exc:
                logger.warning(f"Repair callback failed: {exc}")

        return current, actions

    def audit_and_fix(self, request: CorrectionRequest) -> CorrectionResult:
        """Run bounded audit-and-repair passes until clean or max_passes reached."""
        start = time.monotonic()
        original = request.text or ""
        current = original

        issues = self.audit(request, current)
        quality = self.estimate_quality(current, issues)
        passes: List[CorrectionPass] = []

        max_passes = max(0, int(request.max_passes))
        for pass_num in range(1, max_passes + 1):
            if not issues and quality >= request.target_quality:
                break

            before_q = quality
            repaired, actions = self._repair_pass(request, current, issues)
            new_issues = self.audit(request, repaired)
            after_q = self.estimate_quality(repaired, new_issues)

            passes.append(
                CorrectionPass(
                    pass_number=pass_num,
                    issues_found=issues,
                    actions_taken=actions or ["no_op"],
                    quality_before=before_q,
                    quality_after=after_q,
                )
            )
            current = repaired
            issues = new_issues
            quality = after_q

        passed = (len(issues) == 0) and (quality >= request.target_quality)
        if not issues:
            status = "clean" if not passes else "corrected"
        else:
            status = "unresolved"

        duration_ms = int((time.monotonic() - start) * 1000)
        logger.info(
            f"SelfCorrectionEngine request={request.request_id} status={status} "
            f"passes={len(passes)} quality={quality}"
        )

        return CorrectionResult(
            request_id=request.request_id,
            status=status,
            original_text=original,
            final_text=current,
            passed=passed,
            quality_score=quality,
            issues=issues,
            passes=passes,
            duration_ms=duration_ms,
            metadata={
                "project_id": request.project_id,
                "task_type": request.task_type,
                "target_quality": request.target_quality,
            },
        )


# Default shared SelfCorrectionEngine instance
self_correction_engine = SelfCorrectionEngine()
