"""
core/universal_ai_engine.py

Provider-independent generation facade for NEXORA-AI-STUDIO.

Callers ask for text or JSON. This module picks a provider, then runs the
request through OmniEngine, which supplies retries, fallback, validation,
caching, cancellation, events, and metrics.

A provider is any object with a `name` attribute and a
`complete(prompt, **kwargs) -> str` method. Optionally it can also define
`supports(task_type, options) -> bool` to opt out of certain tasks. The
OpenAI and Gemini providers in ai/ and any test stub all plug in the same way.
"""

from __future__ import annotations

import json
import re
import threading
from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence

from .omni_engine import (
    Handler,
    OmniEngine,
    OmniError,
    OmniRequest,
    OmniResult,
    Validator,
)


class Provider(Protocol):
    name: str

    def complete(self, prompt: str, **kwargs: Any) -> str: ...


# ---------------------------------------------------------------------------
# Provider routing (implements the OmniEngine ModelRouter protocol)
# ---------------------------------------------------------------------------

class ProviderRouter:
    def __init__(self) -> None:
        self._providers: List[Provider] = []
        self._lock = threading.RLock()

    def add(self, provider: Provider, priority: Optional[int] = None) -> None:
        if not getattr(provider, "name", None):
            raise ValueError("provider must have a non-empty 'name'")
        with self._lock:
            if any(p.name == provider.name for p in self._providers):
                raise ValueError(f"provider '{provider.name}' already registered")
            if priority is None:
                self._providers.append(provider)
            else:
                self._providers.insert(priority, provider)

    def remove(self, name: str) -> bool:
        with self._lock:
            before = len(self._providers)
            self._providers = [p for p in self._providers if p.name != name]
            return len(self._providers) != before

    def get(self, name: str) -> Optional[Provider]:
        with self._lock:
            return next((p for p in self._providers if p.name == name), None)

    def names(self) -> List[str]:
        with self._lock:
            return [p.name for p in self._providers]

    def select(self, task_type: str, options: Dict[str, Any]) -> Optional[Provider]:
        excluded = set(options.get("_excluded_models", ()))
        with self._lock:
            candidates = list(self._providers)
        for provider in candidates:  # registration order = priority order
            if provider.name in excluded:
                continue
            supports = getattr(provider, "supports", None)
            if callable(supports) and not supports(task_type, options):
                continue
            return provider
        return None

    def generate(self, model: Provider, prompt: str, **kwargs: Any) -> str:
        return model.complete(prompt, **kwargs)


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_json_output(text: str) -> Any:
    """Parse model output as JSON, tolerating a surrounding ```json fence."""
    return json.loads(_FENCE.sub("", text.strip()).strip())


def _json_validator(output: str, request: OmniRequest) -> Optional[str]:
    try:
        data = parse_json_output(output)
    except json.JSONDecodeError as exc:
        return f"invalid JSON: {exc.msg} (line {exc.lineno})"
    required = request.options.get("required_keys") or ()
    if required and isinstance(data, dict):
        missing = [k for k in required if k not in data]
        if missing:
            return f"missing keys: {', '.join(missing)}"
    return None


# ---------------------------------------------------------------------------
# Facade
# ---------------------------------------------------------------------------

class UniversalAIEngine:
    def __init__(
        self,
        providers: Iterable[Provider] = (),
        default_system: Optional[str] = None,
        **engine_kwargs: Any,
    ) -> None:
        self._router = ProviderRouter()
        for provider in providers:
            self._router.add(provider)
        self._default_system = default_system
        self._engine = OmniEngine(self._router, **engine_kwargs)
        self._engine.register("text", self._provider_handler)
        self._engine.register("json", self._provider_handler, validators=[_json_validator])

    # -- providers ----------------------------------------------------------

    def add_provider(self, provider: Provider, priority: Optional[int] = None) -> None:
        self._router.add(provider, priority)

    def remove_provider(self, name: str) -> bool:
        return self._router.remove(name)

    def providers(self) -> List[str]:
        return self._router.names()

    # -- tasks --------------------------------------------------------------

    def register_task(self, task_type: str, handler: Handler,
                      validators: Sequence[Validator] = ()) -> None:
        """Add a custom task type. The handler receives (request, engine)."""
        self._engine.register(task_type, handler, validators)

    # -- generation ---------------------------------------------------------

    def generate(
        self,
        prompt: str,
        *,
        task_type: str = "text",
        system: Optional[str] = None,
        provider: Optional[str] = None,
        generation: Optional[Dict[str, Any]] = None,
        options: Optional[Dict[str, Any]] = None,
        project_id: Optional[str] = None,
        max_retries: Optional[int] = None,
        timeout_s: Optional[float] = None,
        use_cache: Optional[bool] = None,
    ) -> OmniResult:
        """
        Run a request and return the full result, including failures.

        `generation` holds keyword arguments passed to provider.complete()
        (for example temperature or max_tokens). `provider` prefers a named
        provider and falls back to the others if it fails.
        """
        request_options: Dict[str, Any] = dict(options or {})
        request_options.update({
            "system": system if system is not None else self._default_system,
            "provider": provider,
            "generation": dict(generation or {}),
        })
        request = OmniRequest(
            task_type=task_type,
            prompt=prompt,
            options=request_options,
            project_id=project_id,
            max_retries=max_retries,
            timeout_s=timeout_s,
            use_cache=use_cache,
        )
        return self._engine.run(request)

    def text(self, prompt: str, **kwargs: Any) -> str:
        """Return generated text, or raise OmniError if generation failed."""
        result = self.generate(prompt, task_type="text", **kwargs)
        if not result.ok or result.output is None:
            raise OmniError(result.error or "generation failed")
        return result.output

    def json(self, prompt: str, *, required_keys: Sequence[str] = (), **kwargs: Any) -> Any:
        """Return parsed JSON. Invalid output is retried by the engine."""
        options = {"required_keys": list(required_keys), **kwargs.pop("options", {})}
        result = self.generate(prompt, task_type="json", options=options, **kwargs)
        if not result.ok or result.output is None:
            raise OmniError(result.error or "JSON generation failed")
        return parse_json_output(result.output)

    # -- passthroughs -------------------------------------------------------

    @property
    def engine(self) -> OmniEngine:
        return self._engine

    def cancel(self, request_id: str) -> bool:
        return self._engine.cancel(request_id)

    def metrics(self) -> Dict[str, Any]:
        return self._engine.metrics()

    def health(self) -> Dict[str, Any]:
        return self._engine.health()

    # -- internals ----------------------------------------------------------

    def _provider_handler(self, request: OmniRequest, engine: OmniEngine) -> str:
        options = dict(request.options)
        system = options.get("system")
        preferred = options.get("provider")
        generation = dict(options.get("generation") or {})

        primary = None
        if preferred:
            primary = self._router.get(preferred)
            if primary is None:
                raise OmniError(f"unknown provider '{preferred}'")

        prompt = f"{system}\n\n{request.prompt}" if system else request.prompt
        return engine.generate(
            prompt,
            request.task_type,
            primary_model=primary,
            **generation,
        )
        
