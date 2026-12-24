"""Secret and API key management utilities for NEXORA-AI-STUDIO."""

import os
from pathlib import Path
from typing import Dict, Optional

from utils.exceptions import ConfigurationError, SecurityError
from utils.helpers import mask_secret
from utils.logger import get_logger

logger = get_logger(__name__)

try:
    from config import settings
except Exception:
    settings = None


class SecretManager:
    """Centralized, read-safe loader for environment secrets and API keys."""

    KNOWN_KEYS = (
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "SECRET_KEY",
    )

    def __init__(self, env_file: Optional[Path] = None) -> None:
        self.env_file = Path(env_file) if env_file else None
        self._overrides: Dict[str, str] = {}
        if self.env_file:
            self._load_env_file(self.env_file)

    def _load_env_file(self, path: Path) -> None:
        """Load KEY=VALUE pairs from a .env file into overrides without clobbering os.environ."""
        if not path.is_file():
            logger.warning(f"Env file not found: {path}")
            return
        try:
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ and key not in self._overrides:
                    self._overrides[key] = value
        except OSError as exc:
            raise ConfigurationError(
                f"Failed to read secrets file: {path}",
                details={"error": str(exc)},
            ) from exc

    def set_runtime_secret(self, key: str, value: str) -> None:
        """Set a secret in memory for the current process lifetime only."""
        if not key or not isinstance(key, str):
            raise SecurityError("Invalid secret key name.")
        self._overrides[key.strip()] = value

    def get_secret(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Retrieve a secret from runtime overrides, os.environ, or config settings."""
        if key in self._overrides:
            val = self._overrides[key]
            return val if val != "" else default

        env_val = os.environ.get(key)
        if env_val is not None and env_val != "":
            return env_val

        if settings is not None and hasattr(settings, key):
            cfg_val = getattr(settings, key)
            if isinstance(cfg_val, str) and cfg_val != "":
                return cfg_val

        return default

    def require_secret(self, key: str) -> str:
        """Retrieve a required secret or raise ConfigurationError."""
        value = self.get_secret(key)
        if not value or value.startswith("your_") or value == "change-me-in-production":
            raise ConfigurationError(
                f"Required secret '{key}' is missing or still using a placeholder value.",
                details={"key": key},
            )
        return value

    def has_secret(self, key: str) -> bool:
        """Return True if a non-empty secret is configured for key."""
        return bool(self.get_secret(key))

    def mask(self, key: str, visible_chars: int = 4) -> str:
        """Return a masked representation of a secret safe for logs or UI."""
        return mask_secret(self.get_secret(key), visible_chars=visible_chars)

    def status_report(self) -> Dict[str, Dict[str, object]]:
        """Summarize presence and masked values of known secrets."""
        report: Dict[str, Dict[str, object]] = {}
        for key in self.KNOWN_KEYS:
            value = self.get_secret(key)
            is_placeholder = bool(
                value and (value.startswith("your_") or value == "change-me-in-production")
            )
            report[key] = {
                "configured": bool(value) and not is_placeholder,
                "placeholder": is_placeholder,
                "masked": mask_secret(value) if value else "",
            }
        return report


# Default shared secret manager instance
secret_manager = SecretManager()
