"""Gemini Provider (v1.0.0) for NEXORA-AI-STUDIO.

Wraps Google GenAI SDK (`google-genai`) with safe key lookup via SecretManager,
PromptEngine/TokenManager integration, ResponseEngine normalization, and
graceful offline/unconfigured error reporting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

from ai.prompt_engine import BuiltPrompt
from ai.response_engine import ResponseEnvelope, response_engine
from ai.token_manager import TokenManager, token_manager
from security.secret_manager import SecretManager, secret_manager
from utils.exceptions import AuthenticationError, ConfigurationError, ProviderError
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class GeminiConfig:
    """Configuration for GeminiProvider."""

    default_model: str = "gemini-2.5-flash"
    temperature: float = 0.7
    max_output_tokens: int = 2048
    timeout_seconds: float = 60.0


class GeminiProvider:
    """Adapter for Gemini models in NEXORA-AI-STUDIO."""

    NAME = "gemini"
    VERSION = "1.0.0"

    def __init__(
        self,
        config: Optional[GeminiConfig] = None,
        secrets: SecretManager = secret_manager,
        tokens: TokenManager = token_manager,
        client: Any = None,
    ) -> None:
        self.config = config or GeminiConfig()
        self.secrets = secrets
        self.tokens = tokens
        self._client = client

    def is_configured(self) -> bool:
        return bool(self.secrets.get("GEMINI_API_KEY") or self.secrets.get("GOOGLE_API_KEY"))

    def _get_api_key(self) -> str:
        key = self.secrets.get("GEMINI_API_KEY") or self.secrets.get("GOOGLE_API_KEY")
        if not key:
            raise AuthenticationError("GEMINI_API_KEY / GOOGLE_API_KEY is not configured.")
        return key

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = self._get_api_key()
        try:
            from google import genai  # type: ignore
        except Exception as exc:
            raise ConfigurationError(
                "google-genai SDK is not installed.",
                details={"error": str(exc)},
            ) from exc
        self._client = genai.Client(api_key=api_key)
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

        if isinstance(prompt, BuiltPrompt):
            system_instruction = prompt.system_prompt
            user_text = prompt.user_prompt
        else:
            system_instruction = ""
            user_text = str(prompt)

        prompt_tokens = self.tokens.estimate_tokens(f"{system_instruction}
{user_text}")
        start = time.monotonic()

        try:
            client = self._ensure_client()
            config_kwargs: dict[str, Any] = {
                "temperature": temp,
                "max_output_tokens": max_tokens,
            }
            if system_instruction:
                config_kwargs["system_instruction"] = system_instruction

            resp = client.models.generate_content(
                model=model_name,
                contents=user_text,
                config=config_kwargs,
            )
            raw_text = getattr(resp, "text", None)
            if not raw_text and hasattr(resp, "candidates"):
                raw_text = str(resp)
            raw_text = raw_text or ""
        except (AuthenticationError, ConfigurationError):
            raise
        except Exception as exc:
            raise ProviderError(
                f"Gemini generation failed on model '{model_name}': {exc}",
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


gemini_provider = GeminiProvider()
