"""Provider Health Monitor (v1.0.0) for NEXORA-AI-STUDIO.

Tracks real-time health, latency, rolling error rates, circuit-breaker state
(closed | half_open | open), and configuration readiness across registered
AI providers in ProviderRegistry.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ai.provider_registry import ProviderRegistry, provider_registry
from utils.exceptions import ValidationError
from utils.helpers import utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)

HealthProbe = Callable[[str, Any], bool]


@dataclass
class ProviderHealthState:
    """Health and circuit-breaker telemetry for a single AI provider."""

    provider: str
    configured: bool = False
    healthy: bool = True
    circuit_state: str = "closed"  # closed | half_open | open
    consecutive_failures: int = 0
    total_calls: int = 0
    total_successes: int = 0
    total_failures: int = 0
    avg_latency_ms: float = 0.0
    last_latency_ms: Optional[int] = None
    last_error: Optional[str] = None
    last_checked_at: Optional[str] = None
    opened_at_monotonic: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def error_rate(self) -> float:
        if self.total_calls <= 0:
            return 0.0
        return round(self.total_failures / self.total_calls, 4)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "configured": self.configured,
            "healthy": self.healthy,
            "circuit_state": self.circuit_state,
            "error_rate": self.error_rate,
            "consecutive_failures": self.consecutive_failures,
            "total_calls": self.total_calls,
            "total_successes": self.total_successes,
            "total_failures": self.total_failures,
            "avg_latency_ms": self.avg_latency_ms,
            "last_latency_ms": self.last_latency_ms,
            "last_error": self.last_error,
            "last_checked_at": self.last_checked_at,
            "metadata": dict(self.metadata),
        }


class ProviderHealthMonitor:
    """Thread-safe health tracker and circuit breaker for AI providers."""

    VERSION = "1.0.0"

    def __init__(
        self,
        registry: ProviderRegistry = provider_registry,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
    ) -> None:
        self.registry = registry
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout_s = max(1.0, float(recovery_timeout_s))
        self._lock = threading.RLock()
        self._states: Dict[str, ProviderHealthState] = {}
        self._probes: Dict[str, HealthProbe] = {}

    def register_probe(self, provider_name: str, probe: HealthProbe) -> None:
        key = (provider_name or "").strip().lower()
        if not key:
            raise ValidationError("provider_name cannot be empty.")
        if not callable(probe):
            raise ValidationError("probe must be callable.")
        with self._lock:
            self._probes[key] = probe

    def _get_or_create(self, provider_name: str) -> ProviderHealthState:
        key = (provider_name or "unknown").strip().lower()
        state = self._states.get(key)
        if state is None:
            state = ProviderHealthState(provider=key)
            self._states[key] = state
        return state

    def record_success(self, provider_name: str, latency_ms: int = 0) -> ProviderHealthState:
        key = (provider_name or "unknown").strip().lower()
        with self._lock:
            st = self._get_or_create(key)
            st.total_calls += 1
            st.total_successes += 1
            st.consecutive_failures = 0
            st.last_latency_ms = max(0, int(latency_ms))
            prev_total = st.avg_latency_ms * (st.total_calls - 1)
            st.avg_latency_ms = round((prev_total + st.last_latency_ms) / st.total_calls, 2)
            st.last_error = None
            st.last_checked_at = utc_now_iso()
            st.circuit_state = "closed"
            st.opened_at_monotonic = None
            st.healthy = True
            return st

    def record_failure(self, provider_name: str, error: str, latency_ms: int = 0) -> ProviderHealthState:
        key = (provider_name or "unknown").strip().lower()
        with self._lock:
            st = self._get_or_create(key)
            st.total_calls += 1
            st.total_failures += 1
            st.consecutive_failures += 1
            st.last_latency_ms = max(0, int(latency_ms))
            prev_total = st.avg_latency_ms * (st.total_calls - 1)
            st.avg_latency_ms = round((prev_total + st.last_latency_ms) / st.total_calls, 2)
            st.last_error = str(error)
            st.last_checked_at = utc_now_iso()

            if st.consecutive_failures >= self.failure_threshold:
                st.circuit_state = "open"
                st.opened_at_monotonic = time.monotonic()
                st.healthy = False
                logger.warning(
                    f"ProviderHealthMonitor circuit OPEN for '{key}' after "
                    f"{st.consecutive_failures} failures."
                )
            return st

    def can_execute(self, provider_name: str) -> bool:
        key = (provider_name or "unknown").strip().lower()
        with self._lock:
            st = self._get_or_create(key)
            if st.circuit_state == "closed":
                return True
            if st.circuit_state == "open":
                opened = st.opened_at_monotonic
                if opened is not None and (time.monotonic() - opened) >= self.recovery_timeout_s:
                    st.circuit_state = "half_open"
                    st.healthy = True
                    return True
                return False
            # half_open allows one probe/request
            return True

    def reset_circuit(self, provider_name: str) -> ProviderHealthState:
        key = (provider_name or "unknown").strip().lower()
        with self._lock:
            st = self._get_or_create(key)
            st.circuit_state = "closed"
            st.consecutive_failures = 0
            st.opened_at_monotonic = None
            st.last_error = None
            st.healthy = True
            st.last_checked_at = utc_now_iso()
            return st

    def check_provider(self, provider_name: str) -> ProviderHealthState:
        key = (provider_name or "unknown").strip().lower()
        configured = False
        provider_obj: Any = None
        try:
            provider_obj = self.registry.get(key)
            if callable(getattr(provider_obj, "is_configured", None)):
                configured = bool(provider_obj.is_configured())
            else:
                configured = True
        except Exception as exc:
            with self._lock:
                st = self._get_or_create(key)
                st.configured = False
                st.healthy = False
                st.last_error = str(exc)
                st.last_checked_at = utc_now_iso()
                return st

        start = time.monotonic()
        probe = self._probes.get(key)
        probe_ok = True
        probe_err: Optional[str] = None

        if probe is not None:
            try:
                probe_ok = bool(probe(key, provider_obj))
            except Exception as exc:
                probe_ok = False
                probe_err = str(exc)

        elapsed_ms = int((time.monotonic() - start) * 1000)

        with self._lock:
            st = self._get_or_create(key)
            st.configured = configured
            st.last_latency_ms = elapsed_ms
            st.last_checked_at = utc_now_iso()
            if probe_ok:
                st.last_error = None
                if st.circuit_state != "open":
                    st.healthy = True
            else:
                st.last_error = probe_err or "Health probe returned False."
                st.healthy = False
            return st

    def check_all(self) -> Dict[str, Dict[str, Any]]:
        names = [item["name"] for item in self.registry.list_providers()]
        report: Dict[str, Dict[str, Any]] = {}
        for name in names:
            report[name] = self.check_provider(name).to_dict()
        return report

    def report(self) -> Dict[str, Any]:
        with self._lock:
            providers = {k: v.to_dict() for k, v in sorted(self._states.items())}
            healthy_count = sum(1 for v in self._states.values() if v.healthy)
            return {
                "version": self.VERSION,
                "providers_tracked": len(providers),
                "healthy_count": healthy_count,
                "providers": providers,
            }


provider_health = ProviderHealthMonitor()
