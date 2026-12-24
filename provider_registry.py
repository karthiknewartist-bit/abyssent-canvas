"""Provider Registry (v1.0.0) for NEXORA-AI-STUDIO.

Thread-safe registry for AI providers (Gemini, OpenAI, and custom adapters),
with configuration status checks and default provider resolution.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

from ai.gemini_provider import gemini_provider
from ai.openai_provider import openai_provider
from utils.exceptions import NotFoundError, ValidationError
from utils.logger import get_logger

logger = get_logger(__name__)


class ProviderRegistry:
    """Central registry of AI provider instances."""

    VERSION = "1.0.0"

    def __init__(self, register_defaults: bool = True) -> None:
        self._lock = threading.RLock()
        self._providers: Dict[str, Any] = {}
        self._default_name: str = "gemini"
        if register_defaults:
            self.register("gemini", gemini_provider, set_default=True)
            self.register("openai", openai_provider, set_default=False)

    def register(self, name: str, provider: Any, set_default: bool = False) -> None:
        key = (name or "").strip().lower()
        if not key:
            raise ValidationError("Provider name cannot be empty.")
        with self._lock:
            self._providers[key] = provider
            if set_default or not self._default_name:
                self._default_name = key
        logger.info(f"ProviderRegistry registered provider='{key}'")

    def unregister(self, name: str) -> bool:
        key = (name or "").strip().lower()
        with self._lock:
            return self._providers.pop(key, None) is not None

    def get(self, name: str) -> Any:
        key = (name or "").strip().lower()
        with self._lock:
            prov = self._providers.get(key)
            if prov is None:
                raise NotFoundError(f"AI provider '{name}' is not registered.")
            return prov

    def get_default(self) -> Any:
        return self.get(self._default_name)

    def list_providers(self) -> List[Dict[str, Any]]:
        with self._lock:
            items: List[Dict[str, Any]] = []
            for key, prov in sorted(self._providers.items()):
                configured = bool(prov.is_configured()) if callable(getattr(prov, "is_configured", None)) else True
                items.append(
                    {
                        "name": key,
                        "version": getattr(prov, "VERSION", "unknown"),
                        "configured": configured,
                        "default": (key == self._default_name),
                    }
                )
            return items


provider_registry = ProviderRegistry()
