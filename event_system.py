"""Event System (v1.0.0) for NEXORA-AI-STUDIO.

Provides a thread-safe publish/subscribe event bus with wildcard/pattern
subscriptions, priority ordering, one-shot listeners, bounded event history,
dead-letter capture, and PluginManager bridge support.
"""

from __future__ import annotations

import fnmatch
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from utils.exceptions import ValidationError
from utils.helpers import generate_id, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)

EventCallback = Callable[["Event"], Any]


@dataclass
class Event:
    """Structured event envelope dispatched across NEXORA-AI-STUDIO."""

    name: str
    payload: Dict[str, Any] = field(default_factory=dict)
    source: str = "core"
    project_id: Optional[str] = None
    event_id: str = field(default_factory=lambda: generate_id("evt"))
    timestamp: str = field(default_factory=utc_now_iso)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "name": self.name,
            "source": self.source,
            "project_id": self.project_id,
            "timestamp": self.timestamp,
            "payload": dict(self.payload),
            "metadata": dict(self.metadata),
        }


@dataclass
class Subscription:
    """Registered listener entry on EventBus."""

    sub_id: str
    pattern: str
    callback: EventCallback
    priority: int = 50
    once: bool = False
    enabled: bool = True
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class DeadLetterEntry:
    """Captures an event that raised an unhandled exception in a listener."""

    event: Event
    sub_id: str
    pattern: str
    error: str
    recorded_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event": self.event.to_dict(),
            "sub_id": self.sub_id,
            "pattern": self.pattern,
            "error": self.error,
            "recorded_at": self.recorded_at,
        }


class EventBus:
    """Thread-safe pub/sub bus with wildcard patterns, priorities, and history."""

    VERSION = "1.0.0"

    def __init__(
        self,
        max_history: int = 500,
        max_dead_letters: int = 200,
    ) -> None:
        self.max_history = max(0, int(max_history))
        self.max_dead_letters = max(0, int(max_dead_letters))
        self._lock = threading.RLock()
        self._subscriptions: Dict[str, Subscription] = {}
        self._history: List[Event] = []
        self._dead_letters: List[DeadLetterEntry] = []
        self._emit_counts: Dict[str, int] = {}

    def subscribe(
        self,
        pattern: str,
        callback: EventCallback,
        priority: int = 50,
        once: bool = False,
    ) -> str:
        """Subscribe to exact event names or glob patterns (e.g., 'workflow.*', '*')."""
        clean_pattern = (pattern or "").strip()
        if not clean_pattern:
            raise ValidationError("Event subscription pattern cannot be empty.")
        if not callable(callback):
            raise ValidationError("Event callback must be callable.")

        sub_id = generate_id("sub")
        sub = Subscription(
            sub_id=sub_id,
            pattern=clean_pattern,
            callback=callback,
            priority=int(priority),
            once=bool(once),
            enabled=True,
        )
        with self._lock:
            self._subscriptions[sub_id] = sub
        logger.debug(f"EventBus subscribed sub_id={sub_id} pattern='{clean_pattern}' once={once}")
        return sub_id

    def subscribe_once(
        self,
        pattern: str,
        callback: EventCallback,
        priority: int = 50,
    ) -> str:
        """Convenience wrapper for a one-shot subscription."""
        return self.subscribe(pattern=pattern, callback=callback, priority=priority, once=True)

    def unsubscribe(self, sub_id: str) -> bool:
        """Remove a subscription by ID."""
        with self._lock:
            return self._subscriptions.pop(sub_id, None) is not None

    def set_subscription_enabled(self, sub_id: str, enabled: bool) -> bool:
        with self._lock:
            sub = self._subscriptions.get(sub_id)
            if sub is None:
                return False
            sub.enabled = bool(enabled)
            return True

    def list_subscriptions(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "sub_id": s.sub_id,
                    "pattern": s.pattern,
                    "priority": s.priority,
                    "once": s.once,
                    "enabled": s.enabled,
                    "created_at": s.created_at,
                }
                for s in sorted(self._subscriptions.values(), key=lambda x: x.priority)
            ]

    @staticmethod
    def _matches(pattern: str, event_name: str) -> bool:
        if pattern == "*":
            return True
        if "*" in pattern or "?" in pattern or "[" in pattern:
            return fnmatch.fnmatchcase(event_name, pattern)
        return pattern == event_name

    def emit(
        self,
        name: str,
        payload: Optional[Dict[str, Any]] = None,
        source: str = "core",
        project_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        stop_on_error: bool = False,
    ) -> Event:
        """Publish an event synchronously to matching subscribers in priority order."""
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValidationError("Event name cannot be empty.")

        event = Event(
            name=clean_name,
            payload=dict(payload or {}),
            source=source,
            project_id=project_id,
            metadata=dict(metadata or {}),
        )

        start = time.monotonic()
        with self._lock:
            self._emit_counts[clean_name] = self._emit_counts.get(clean_name, 0) + 1
            if self.max_history > 0:
                self._history.append(event)
                if len(self._history) > self.max_history:
                    self._history = self._history[-self.max_history :]

            matched = [
                sub
                for sub in self._subscriptions.values()
                if sub.enabled and self._matches(sub.pattern, clean_name)
            ]
            matched.sort(key=lambda s: s.priority)

        to_remove: List[str] = []
        for sub in matched:
            try:
                sub.callback(event)
                if sub.once:
                    to_remove.append(sub.sub_id)
            except Exception as exc:
                err_msg = str(exc)
                logger.warning(
                    f"EventBus listener error event='{clean_name}' sub_id={sub.sub_id}: {err_msg}"
                )
                with self._lock:
                    if self.max_dead_letters > 0:
                        self._dead_letters.append(
                            DeadLetterEntry(
                                event=event,
                                sub_id=sub.sub_id,
                                pattern=sub.pattern,
                                error=err_msg,
                            )
                        )
                        if len(self._dead_letters) > self.max_dead_letters:
                            self._dead_letters = self._dead_letters[-self.max_dead_letters :]
                if stop_on_error:
                    raise

        if to_remove:
            with self._lock:
                for sub_id in to_remove:
                    self._subscriptions.pop(sub_id, None)

        elapsed_ms = round((time.monotonic() - start) * 1000, 2)
        logger.debug(
            f"EventBus emitted event='{clean_name}' id={event.event_id} "
            f"listeners={len(matched)} elapsed_ms={elapsed_ms}"
        )
        return event

    def bridge_plugin_manager(
        self,
        plugin_manager: Any,
        pattern: str = "*",
        hook_name: str = "on_event",
    ) -> str:
        """Forward matching EventBus events into PluginManager hooks."""
        def _forward(event: Event) -> None:
            if hasattr(plugin_manager, "invoke_hook"):
                plugin_manager.invoke_hook(hook_name, event.to_dict())

        return self.subscribe(pattern=pattern, callback=_forward, priority=90)

    def get_history(
        self,
        event_name: Optional[str] = None,
        project_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Retrieve recent emitted events filtered by name or project_id."""
        with self._lock:
            items = list(self._history)
        if event_name:
            items = [e for e in items if e.name == event_name]
        if project_id:
            items = [e for e in items if e.project_id == project_id]
        return [e.to_dict() for e in items[-max(1, limit) :]]

    def get_dead_letters(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return [d.to_dict() for d in self._dead_letters[-max(1, limit) :]]

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()
            self._dead_letters.clear()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "version": self.VERSION,
                "active_subscriptions": len(self._subscriptions),
                "history_size": len(self._history),
                "dead_letters": len(self._dead_letters),
                "total_emitted": sum(self._emit_counts.values()),
                "by_event": dict(self._emit_counts),
            }


# Default shared EventBus instance
event_bus = EventBus()
