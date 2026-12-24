"""Central Configuration (config.py) for NEXORA-AI-STUDIO.

Loads environment settings cleanly (with optional python-dotenv support),
exposes typed configuration dataclasses with .to_dict(), enforces THE ABYSSENT
canon/theme defaults, and provides a thread-safe singleton `settings`.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from dotenv import load_dotenv  # type: ignore
except ImportError:  # pragma: no cover
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parent

MIDNIGHT_CYAN_THEME: Dict[str, str] = {
    "bg": "#090B18",
    "accent_primary": "#8B5CF6",
    "accent_secondary": "#22D3EE",
    "text": "#F8FAFC",
}

DEFAULT_FORBIDDEN_CANON_TERMS: List[str] = [
    "game system",
    "status window",
    "level up",
    "dungeon",
    "quest",
    "exp",
    "hp",
    "mp",
    "pavan",
]


def _get_env_str(key: str, default: str) -> str:
    val = os.getenv(key)
    return val.strip() if val is not None and val.strip() else default


def _get_env_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None or not val.strip():
        return default
    try:
        return int(val.strip())
    except ValueError:
        return default


def _get_env_float(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None or not val.strip():
        return default
    try:
        return float(val.strip())
    except ValueError:
        return default


def _get_env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None or not val.strip():
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _get_env_csv(key: str, default: List[str]) -> List[str]:
    val = os.getenv(key)
    if val is None or not val.strip():
        return list(default)
    return [item.strip().lower() for item in val.split(",") if item.strip()]


@dataclass
class PathConfig:
    """Filesystem paths for NEXORA-AI-STUDIO."""

    root: Path = PROJECT_ROOT
    storage_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "storage")
    logs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")
    database_path: Path = field(default_factory=lambda: PROJECT_ROOT / "database" / "nexora.db")
    cache_dir: Path = field(default_factory=lambda: PROJECT_ROOT / ".cache")

    def ensure_dirs(self) -> None:
        for folder in (
            self.storage_dir,
            self.storage_dir / "projects",
            self.storage_dir / "characters",
            self.storage_dir / "artwork",
            self.storage_dir / "videos",
            self.storage_dir / "subtitles",
            self.storage_dir / "exports",
            self.logs_dir,
            self.database_path.parent,
            self.cache_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "root": str(self.root),
            "storage_dir": str(self.storage_dir),
            "logs_dir": str(self.logs_dir),
            "database_path": str(self.database_path),
            "cache_dir": str(self.cache_dir),
        }


@dataclass
class ProviderConfig:
    """AI provider keys, models, and routing parameters."""

    gemini_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    default_provider: str = "gemini"
    gemini_model: str = "gemini-2.5-flash"
    openai_model: str = "gpt-4o-mini"
    request_timeout_seconds: int = 45
    max_retries: int = 2
    default_budget_usd: float = 0.01

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gemini_configured": bool(self.gemini_api_key),
            "openai_configured": bool(self.openai_api_key),
            "default_provider": self.default_provider,
            "gemini_model": self.gemini_model,
            "openai_model": self.openai_model,
            "request_timeout_seconds": self.request_timeout_seconds,
            "max_retries": self.max_retries,
            "default_budget_usd": self.default_budget_usd,
        }


@dataclass
class CanonConfig:
    """Project defaults and THE ABYSSENT canon enforcement settings."""

    project_id: str = "the_abyssent"
    character_age_mode: str = "kael_45"
    enforce_canon: bool = True
    forbidden_terms: List[str] = field(default_factory=lambda: list(DEFAULT_FORBIDDEN_CANON_TERMS))
    manhwa_panels_min: int = 2
    manhwa_panels_max: int = 3
    theme: Dict[str, str] = field(default_factory=lambda: dict(MIDNIGHT_CYAN_THEME))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "project_id": self.project_id,
            "character_age_mode": self.character_age_mode,
            "enforce_canon": self.enforce_canon,
            "forbidden_terms": list(self.forbidden_terms),
            "manhwa_panels_min": self.manhwa_panels_min,
            "manhwa_panels_max": self.manhwa_panels_max,
            "theme": dict(self.theme),
        }


@dataclass
class AppSettings:
    """Root application settings container for NEXORA-AI-STUDIO."""

    app_name: str = "NEXORA-AI-STUDIO"
    version: str = "2.1.0"
    env: str = "development"
    log_level: str = "INFO"
    cache_ttl_seconds: int = 300
    cache_max_entries: int = 512
    paths: PathConfig = field(default_factory=PathConfig)
    providers: ProviderConfig = field(default_factory=ProviderConfig)
    canon: CanonConfig = field(default_factory=CanonConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "app_name": self.app_name,
            "version": self.version,
            "env": self.env,
            "log_level": self.log_level,
            "cache_ttl_seconds": self.cache_ttl_seconds,
            "cache_max_entries": self.cache_max_entries,
            "paths": self.paths.to_dict(),
            "providers": self.providers.to_dict(),
            "canon": self.canon.to_dict(),
        }


class ConfigManager:
    """Thread-safe loader and manager for AppSettings."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._settings: Optional[AppSettings] = None

    def load(self, env_file: Optional[Path] = None, force_reload: bool = False) -> AppSettings:
        with self._lock:
            if self._settings is not None and not force_reload:
                return self._settings

            if load_dotenv is not None:
                target_env = env_file or (PROJECT_ROOT / ".env")
                if target_env.is_file():
                    load_dotenv(dotenv_path=target_env, override=False)

            root_dir = Path(_get_env_str("NEXORA_ROOT", str(PROJECT_ROOT))).resolve()
            paths = PathConfig(
                root=root_dir,
                storage_dir=Path(_get_env_str("NEXORA_STORAGE_DIR", str(root_dir / "storage"))),
                logs_dir=Path(_get_env_str("NEXORA_LOGS_DIR", str(root_dir / "logs"))),
                database_path=Path(
                    _get_env_str("NEXORA_DB_PATH", str(root_dir / "database" / "nexora.db"))
                ),
                cache_dir=Path(_get_env_str("NEXORA_CACHE_DIR", str(root_dir / ".cache"))),
            )

            providers = ProviderConfig(
                gemini_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
                openai_api_key=os.getenv("OPENAI_API_KEY"),
                default_provider=_get_env_str("NEXORA_DEFAULT_PROVIDER", "gemini"),
                gemini_model=_get_env_str("GEMINI_MODEL", "gemini-2.5-flash"),
                openai_model=_get_env_str("OPENAI_MODEL", "gpt-4o-mini"),
                request_timeout_seconds=_get_env_int("NEXORA_TIMEOUT_SECONDS", 45),
                max_retries=_get_env_int("NEXORA_MAX_RETRIES", 2),
                default_budget_usd=_get_env_float("NEXORA_DEFAULT_BUDGET_USD", 0.01),
            )

            canon = CanonConfig(
                project_id=_get_env_str("NEXORA_PROJECT_ID", "the_abyssent"),
                character_age_mode=_get_env_str("NEXORA_AGE_MODE", "kael_45"),
                enforce_canon=_get_env_bool("NEXORA_ENFORCE_CANON", True),
                forbidden_terms=_get_env_csv(
                    "NEXORA_FORBIDDEN_TERMS", DEFAULT_FORBIDDEN_CANON_TERMS
                ),
                manhwa_panels_min=_get_env_int("NEXORA_PANELS_MIN", 2),
                manhwa_panels_max=_get_env_int("NEXORA_PANELS_MAX", 3),
            )

            settings = AppSettings(
                app_name=_get_env_str("NEXORA_APP_NAME", "NEXORA-AI-STUDIO"),
                version=_get_env_str("NEXORA_VERSION", "2.1.0"),
                env=_get_env_str("NEXORA_ENV", "development"),
                log_level=_get_env_str("NEXORA_LOG_LEVEL", "INFO"),
                cache_ttl_seconds=_get_env_int("NEXORA_CACHE_TTL_SECONDS", 300),
                cache_max_entries=_get_env_int("NEXORA_CACHE_MAX_ENTRIES", 512),
                paths=paths,
                providers=providers,
                canon=canon,
            )
            self._settings = settings
            return settings

    @property
    def settings(self) -> AppSettings:
        return self.load()


config_manager = ConfigManager()
settings: AppSettings = config_manager.settings
