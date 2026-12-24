"""Retry Engine (v1.0.0) for NEXORA-AI-STUDIO.

Provides bounded, thread-safe retry execution with exponential backoff,
jitter, error classification (retryable vs non-retryable), deadline/timeout
checks, attempt telemetry, and decorator support for AI provider calls.
"""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Type

from utils.exceptions import NexoraError, ValidationError
from utils.helpers import generate_id, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_RETRYABLE_STATUS_CODES = (408, 429, 500, 502, 503, 504)
DEFAULT_RETRYABLE_KEYWORDS = (
    "timeout",
    "timed out",
    "rate limit",
    "quota",
    "resource exhausted",
    "temporarily unavailable",
    "connection reset",
    "connection aborted",
    "503",
    "502",
    "429",
)


@dataclass
class RetryPolicy:
    """Configuration for bounded retry behavior."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 15.0
    backoff_multiplier: float = 2.0
    jitter_ratio: float = 0.2
    timeout_seconds: Optional[float] = None
    retryable_exceptions: Tuple[Type[BaseException], ...] = (
        TimeoutError,
        ConnectionError,
    )
    non_retryable_exceptions: Tuple[Type[BaseException], ...] = (
        ValidationError,
        ValueError,
        KeyError,
    )
    retryable_keywords: Tuple[str, ...] = DEFAULT_RETRYABLE_KEYWORDS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_attempts": self.max_attempts,
            "base_delay_seconds": self.base_delay_seconds,
            "max_delay_seconds": self.max_delay_seconds,
            "backoff_multiplier": self.backoff_multiplier,
            "jitter_ratio": self.jitter_ratio,
            "timeout_seconds": self.timeout_seconds,
            "retryable_exceptions": [e.__name__ for e in self.retryable_exceptions],
            "non_retryable_exceptions": [e.__name__ for e in self.non_retryable_exceptions],
            "retryable_keywords": list(self.retryable_keywords),
        }


@dataclass
class RetryAttemptRecord:
    """Telemetry record for a single execution attempt."""

    attempt: int
    status: str  # success | failed | skipped
    delay_before_seconds: float = 0.0
    duration_ms: int = 0
    error: Optional[str] = None
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempt": self.attempt,
            "status": self.status,
            "delay_before_seconds": self.delay_before_seconds,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "timestamp": self.timestamp,
        }


@dataclass
class RetryOutcome:
    """Final result of executing a callable under RetryEngine."""

    operation_id: str
    operation_name: str
    succeeded: bool
    value: Any = None
    attempts_used: int = 0
    total_duration_ms: int = 0
    error: Optional[str] = None
    records: List[RetryAttemptRecord] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "operation_name": self.operation_name,
            "succeeded": self.succeeded,
            "attempts_used": self.attempts_used,
            "total_duration_ms": self.total_duration_ms,
            "error": self.error,
            "records": [r.to_dict() for r in self.records],
            "metadata": dict(self.metadata),
        }


class RetryEngine:
    """Thread-safe retry runner with backoff, jitter, classification, and stats."""

    VERSION = "1.0.0"

    def __init__(
        self,
        default_policy: Optional[RetryPolicy] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.default_policy = default_policy or RetryPolicy()
        self._sleep = sleep_fn
        self._rng = rng or random.Random()
        self._lock = threading.RLock()
        self._stats: Dict[str, int] = {
            "operations": 0,
            "succeeded": 0,
            "failed": 0,
            "total_attempts": 0,
            "retries_performed": 0,
        }

    def is_retryable_error(
        self,
        exc: BaseException,
        policy: Optional[RetryPolicy] = None,
    ) -> bool:
        """Determine whether an exception should trigger another attempt."""
        active = policy or self.default_policy

        if isinstance(exc, active.non_retryable_exceptions):
            return False
        if isinstance(exc, active.retryable_exceptions):
            return True

        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int) and status_code in DEFAULT_RETRYABLE_STATUS_CODES:
            return True

        msg = str(exc).lower()
        return any(kw in msg for kw in active.retryable_keywords)

    def compute_delay(
        self,
        attempt_number: int,
        policy: Optional[RetryPolicy] = None,
    ) -> float:
        """Compute exponential backoff delay with bounded jitter."""
        active = policy or self.default_policy
        exp_delay = active.base_delay_seconds * (
            active.backoff_multiplier ** max(0, attempt_number - 1)
        )
        capped = min(active.max_delay_seconds, max(0.0, exp_delay))
        jitter_span = capped * max(0.0, min(1.0, active.jitter_ratio))
        if jitter_span > 0.0:
            capped = max(0.0, capped + self._rng.uniform(-jitter_span, jitter_span))
        return round(min(active.max_delay_seconds, capped), 4)

    def execute_with_outcome(
        self,
        fn: Callable[[], Any],
        policy: Optional[RetryPolicy] = None,
        operation_name: str = "operation",
        on_retry: Optional[Callable[[int, BaseException, float], None]] = None,
    ) -> RetryOutcome:
        """Execute `fn` under a RetryPolicy and return a structured RetryOutcome."""
        active = policy or self.default_policy
        max_attempts = max(1, int(active.max_attempts))
        op_id = generate_id("retry")
        start = time.monotonic()
        deadline = (
            start + float(active.timeout_seconds)
            if active.timeout_seconds is not None and active.timeout_seconds > 0
            else None
        )

        records: List[RetryAttemptRecord] = []
        last_error: Optional[str] = None
        retries_in_op = 0

        for attempt in range(1, max_attempts + 1):
            if deadline is not None and time.monotonic() >= deadline:
                last_error = f"Retry deadline ({active.timeout_seconds}s) exceeded."
                records.append(
                    RetryAttemptRecord(
                        attempt=attempt,
                        status="skipped",
                        error=last_error,
                    )
                )
                break

            attempt_start = time.monotonic()
            try:
                value = fn()
                attempt_ms = int((time.monotonic() - attempt_start) * 1000)
                records.append(
                    RetryAttemptRecord(
                        attempt=attempt,
                        status="success",
                        duration_ms=attempt_ms,
                    )
                )
                total_ms = int((time.monotonic() - start) * 1000)
                self._record_stats(succeeded=True, attempts=attempt, retries=retries_in_op)
                return RetryOutcome(
                    operation_id=op_id,
                    operation_name=operation_name,
                    succeeded=True,
                    value=value,
                    attempts_used=attempt,
                    total_duration_ms=total_ms,
                    records=records,
                )
            except BaseException as exc:
                attempt_ms = int((time.monotonic() - attempt_start) * 1000)
                last_error = str(exc) or exc.__class__.__name__
                can_retry = (attempt < max_attempts) and self.is_retryable_error(exc, active)

                delay = 0.0
                if can_retry:
                    delay = self.compute_delay(attempt, active)
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            can_retry = False
                            delay = 0.0
                        else:
                            delay = min(delay, remaining)

                records.append(
                    RetryAttemptRecord(
                        attempt=attempt,
                        status="failed",
                        delay_before_seconds=delay if can_retry else 0.0,
                        duration_ms=attempt_ms,
                        error=last_error,
                    )
                )

                if not can_retry:
                    break

                retries_in_op += 1
                logger.warning(
                    f"RetryEngine '{operation_name}' attempt {attempt}/{max_attempts} failed "
                    f"({last_error}); retrying in {delay}s."
                )
                if on_retry is not None:
                    try:
                        on_retry(attempt, exc, delay)
                    except Exception as cb_exc:
                        logger.warning(f"RetryEngine on_retry callback error: {cb_exc}")
                if delay > 0:
                    self._sleep(delay)

        total_ms = int((time.monotonic() - start) * 1000)
        attempts_used = len(records)
        self._record_stats(succeeded=False, attempts=attempts_used, retries=retries_in_op)
        return RetryOutcome(
            operation_id=op_id,
            operation_name=operation_name,
            succeeded=False,
            value=None,
            attempts_used=attempts_used,
            total_duration_ms=total_ms,
            error=last_error or "unknown_error",
            records=records,
        )

    def execute(
        self,
        fn: Callable[[], Any],
        policy: Optional[RetryPolicy] = None,
        operation_name: str = "operation",
        reraise: bool = True,
    ) -> Any:
        """Execute `fn` with retries; raises the last NexoraError/RuntimeError if `reraise=True`."""
        outcome = self.execute_with_outcome(fn=fn, policy=policy, operation_name=operation_name)
        if outcome.succeeded:
            return outcome.value
        if reraise:
            raise NexoraError(
                f"Operation '{operation_name}' failed after {outcome.attempts_used} attempt(s): "
                f"{outcome.error}",
                details={"operation_id": outcome.operation_id, "attempts": outcome.attempts_used},
            )
        return None

    def decorator(
        self,
        policy: Optional[RetryPolicy] = None,
        operation_name: Optional[str] = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator wrapping a callable with RetryEngine execution."""
        def _wrap(func: Callable[..., Any]) -> Callable[..., Any]:
            op_label = operation_name or getattr(func, "__name__", "wrapped_call")

            def _inner(*args: Any, **kwargs: Any) -> Any:
                return self.execute(
                    fn=lambda: func(*args, **kwargs),
                    policy=policy,
                    operation_name=op_label,
                    reraise=True,
                )

            return _inner

        return _wrap

    def _record_stats(self, succeeded: bool, attempts: int, retries: int) -> None:
        with self._lock:
            self._stats["operations"] += 1
            self._stats["succeeded"] += 1 if succeeded else 0
            self._stats["failed"] += 0 if succeeded else 1
            self._stats["total_attempts"] += attempts
            self._stats["retries_performed"] += retries

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            ops = self._stats["operations"]
            success_rate = round(self._stats["succeeded"] / ops, 3) if ops else 0.0
            return {
                "version": self.VERSION,
                **self._stats,
                "success_rate": success_rate,
            }

    @staticmethod
    def summarize_keywords(keywords: Iterable[str]) -> List[str]:
        return sorted({k.strip().lower() for k in keywords if k and k.strip()})


# Default shared RetryEngine instance
retry_engine = RetryEngine()
