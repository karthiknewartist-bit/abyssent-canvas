"""Retry Engine (v1.0.0) for NEXORA-AI-STUDIO.

Executes callables with bounded retries, exponential backoff + jitter,
retryable error classification, and telemetry hooks.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Tuple, Type

from utils.exceptions import AuthenticationError, NexoraError, ValidationError
from utils.logger import get_logger

logger = get_logger(__name__)

NON_RETRYABLE_EXCEPTIONS: Tuple[Type[BaseException], ...] = (
    ValidationError,
    AuthenticationError,
)


@dataclass
class RetryPolicy:
    """Configuration for bounded retry attempts."""

    max_retries: int = 2
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    backoff_factor: float = 2.0
    jitter_s: float = 0.25
    non_retryable: Tuple[Type[BaseException], ...] = NON_RETRYABLE_EXCEPTIONS


class RetryEngine:
    """Deterministic retry executor for AI provider calls."""

    VERSION = "1.0.0"

    def __init__(
        self,
        policy: Optional[RetryPolicy] = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.policy = policy or RetryPolicy()
        self._sleeper = sleeper

    def compute_delay(self, attempt: int, policy: Optional[RetryPolicy] = None) -> float:
        p = policy or self.policy
        exp = p.base_delay_s * (p.backoff_factor ** max(0, attempt - 1))
        jitter = random.uniform(0.0, max(0.0, p.jitter_s))
        return min(p.max_delay_s, exp + jitter)

    def execute(
        self,
        fn: Callable[[], Any],
        policy: Optional[RetryPolicy] = None,
        retry_on: Optional[Iterable[Type[BaseException]]] = None,
    ) -> Any:
        p = policy or self.policy
        extra_retryable = tuple(retry_on) if retry_on else ()
        max_attempts = max(1, int(p.max_retries) + 1)
        last_exc: Optional[BaseException] = None

        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except p.non_retryable as exc:
                logger.warning(f"RetryEngine non-retryable error on attempt {attempt}: {exc}")
                raise
            except Exception as exc:
                last_exc = exc
                if extra_retryable and not isinstance(exc, extra_retryable):
                    raise
                if attempt >= max_attempts:
                    break
                delay = self.compute_delay(attempt, p)
                logger.warning(
                    f"RetryEngine attempt {attempt}/{max_attempts} failed ({exc}); "
                    f"retrying in {delay:.2f}s."
                )
                self._sleeper(delay)

        assert last_exc is not None
        if isinstance(last_exc, NexoraError):
            raise last_exc
        raise NexoraError(f"Operation failed after {max_attempts} attempts: {last_exc}") from last_exc


retry_engine = RetryEngine()
