"""OpenAI Provider (v1.0.0) for NEXORA-AI-STUDIO.

Wraps the OpenAI SDK (`openai`) with safe key lookup via SecretManager,
PromptEngine/TokenManager integration, ResponseEngine normalization, and
consistent error reporting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ai.prompt_engine import BuiltPrompt
from ai.response_engine import ResponseEnvelope, response_engine
from ai.token_manager import TokenManager, token_manager
from security.secret_manager import SecretManager, secret_manager
from utils.exceptions import AuthenticationError, ConfigurationError, ProviderError
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class OpenAIConfig:
    """Configuration for OpenAIProvider."""

    default_model: str = "gpt-4o-mini"
    temperature: float = 0.7
    max_output_tokens: int = 2048
    timeout_seconds: float = 60.0


class OpenAIProvider:
    """Adapter for OpenAI chat/responses models in NEXORA-AI-STUDIO."""

    NAME = "openai"
    VERSION = "1.0.0"

    def __init__(
        self,
        config: Optional[OpenAIConfig] = None,
        secrets: SecretManager = secret_manager,
        tokens: TokenManager = token_manager,
        client: Any = None,
    ) -> None:
        self.config = config or OpenAIConfig()
        self.secrets = secrets
        self.tokens = tokens
        self._client = client

    def is_configured(self) -> bool:
        return bool(self.secrets.get("OPENAI_API_KEY"))

    def _get_api_key(self) -> str:
        key = self.secrets.get("OPENAI_API_KEY")
        if not key:
            raise AuthenticationError("OPENAI_API_KEY is not configured.")
        return key

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = self._get_api_key()
        try:
            from openai import OpenAI  # type: ignore
        except Exception as exc:
            raise ConfigurationError(
                "openai SDK is not installed.",
                details={"error": str(exc)},
            ) from exc
        self._client = OpenAI(api_key=api_key, timeout=self.config.timeout_seconds)
        return self._client

    def generate(
        self,
        prompt: str | BuiltPrompt,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        enforce_canon: bool = True,
    ) -> ResponseEnvelope:
        model_name = model or self.config.default_model
        temp = self.config.temperature if temperature is None else float(temperature)
        max_tokens = (
            self.config.max_output_tokens
            if max_output_tokens is None
            else int(max_output_tokens)
        )

        messages: List[Dict[str, str]] = []
        if isinstance(prompt, BuiltPrompt):
            if prompt.system_prompt:
                messages.append({"role": "system", "content": prompt.system_prompt})
            user_text = prompt.user_prompt
        else:
            user_text = str(prompt)
        messages.append({"role": "user", "content": user_text})

        prompt_tokens = self.tokens.estimate_tokens("
".join(m["content"] for m in messages))
        start = time.monotonic()

        try:
            client = self._ensure_client()
            resp = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temp,
                max_tokens=max_tokens,
            )
            choices = getattr(resp, "choices", None) or []
            raw_text = ""
            if choices:
                msg = getattr(choices[0], "message", None)
                raw_text = getattr(msg, "content", "") or ""
        except (AuthenticationError, ConfigurationError):
            raise
        except Exception as exc:
            raise ProviderError(
                f"OpenAI generation failed on model '{model_name}': {exc}",
                details={"provider": self.NAME, "model": model_name},
            ) from exc

        latency_ms = int((time.monotonic() - start) * 1000)
        completion_tokens = self.tokens.estimate_tokens(raw_text)
        cost_usd = self.tokens.estimate_cost_usd(model_name, prompt_tokens, completion_tokens)
        self.tokens.record_usage(self.NAME, model_name, prompt_tokens, completion_tokens, cost_usd)

        return response_engine.process(
            raw_text=raw_text,
            provider=self.NAME,
            model=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=cost_usd,
            latency_ms=latency_ms,
            enforce_canon=enforce_canon,
        )


openai_provider = OpenAIProvider()
