"""AI package initializer for NEXORA-AI-STUDIO.

Exports provider adapters, registry, prompt/response engines, token ledger,
retry/fallback executors, and shared singletons.
"""

from __future__ import annotations

from ai.fallback_engine import (
    FallbackAttempt,
    FallbackEngine,
    FallbackResult,
    fallback_engine,
)
from ai.gemini_provider import GeminiConfig, GeminiProvider, gemini_provider
from ai.openai_provider import OpenAIConfig, OpenAIProvider, openai_provider
from ai.prompt_engine import (
    AGE_MODE_DIRECTIVES,
    TASK_SYSTEM_TEMPLATES,
    BuiltPrompt,
    PromptEngine,
    PromptSpec,
    prompt_engine,
)
from ai.provider_registry import ProviderRegistry, provider_registry
from ai.response_engine import ResponseEngine, ResponseEnvelope, response_engine
from ai.retry_engine import NON_RETRYABLE_EXCEPTIONS, RetryEngine, RetryPolicy, retry_engine
from ai.token_manager import (
    DEFAULT_CONTEXT_WINDOWS,
    DEFAULT_COST_PER_1K,
    TokenManager,
    UsageRecord,
    token_manager,
)

__all__ = [
    "AGE_MODE_DIRECTIVES",
    "DEFAULT_CONTEXT_WINDOWS",
    "DEFAULT_COST_PER_1K",
    "TASK_SYSTEM_TEMPLATES",
    "NON_RETRYABLE_EXCEPTIONS",
    "BuiltPrompt",
    "FallbackAttempt",
    "FallbackEngine",
    "FallbackResult",
    "GeminiConfig",
    "GeminiProvider",
    "OpenAIConfig",
    "OpenAIProvider",
    "PromptEngine",
    "PromptSpec",
    "ProviderRegistry",
    "ResponseEngine",
    "ResponseEnvelope",
    "RetryEngine",
    "RetryPolicy",
    "TokenManager",
    "UsageRecord",
    "fallback_engine",
    "gemini_provider",
    "openai_provider",
    "prompt_engine",
    "provider_registry",
    "response_engine",
    "retry_engine",
    "token_manager",
]
