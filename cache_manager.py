"""TTL-aware in-memory and disk cache manager for NEXORA-AI-STUDIO."""

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from utils.exceptions import StorageError
from utils.file_handler import ensure_directory
from utils.logger import get_logger

logger = get_logger(__name__)

try:
    from config import settings
    DEFAULT_CACHE_DIR = settings.STORAGE_DIR / "cache"
except Exception:
    DEFAULT_CACHE_DIR = Path("storage/cache")


class CacheManager:
    """Thread-safe cache with optional disk persistence and TTL expiration."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        default_ttl: int = 3600,
        enable_disk: bool = True,
        max_memory_items: int = 512,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self.default_ttl = max(0, int(default_ttl))
        self.enable_disk = enable_disk
        self.max_memory_items = max(1, int(max_memory_items))

        self._lock = threading.RLock()
        self._memory: Dict[str, Dict[str, Any]] = {}

        if self.enable_disk:
            ensure_directory(self.cache_dir)

    @staticmethod
    def _normalize_key(key: str) -> str:
        """Hash arbitrary cache keys into a safe, fixed-length identifier."""
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def _disk_path(self, hashed_key: str) -> Path:
        return self.cache_dir / f"{hashed_key}.json"

    @staticmethod
    def _is_expired(entry: Dict[str, Any]) -> bool:
        expires_at = entry.get("expires_at")
        if expires_at is None:
            return False
        return time.time() >= float(expires_at)

    def _evict_if_needed(self) -> None:
        if len(self._memory) < self.max_memory_items:
            return
        # Remove expired entries first, then oldest inserted/accessed entry
        expired_keys = [k for k, v in self._memory.items() if self._is_expired(v)]
        for k in expired_keys:
            del self._memory[k]
        if len(self._memory) >= self.max_memory_items and self._memory:
            oldest_key = min(
                self._memory.keys(),
                key=lambda k: self._memory[k].get("updated_at", 0.0),
            )
            del self._memory[oldest_key]

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a cached value if present and not expired."""
        hashed = self._normalize_key(key)
        with self._lock:
            entry = self._memory.get(hashed)
            if entry is not None:
                if self._is_expired(entry):
                    del self._memory[hashed]
                else:
                    entry["updated_at"] = time.time()
                    return entry.get("value")

            if self.enable_disk:
                path = self._disk_path(hashed)
                if path.is_file():
                    try:
                        disk_entry = json.loads(path.read_text(encoding="utf-8"))
                        if self._is_expired(disk_entry):
                            path.unlink(missing_ok=True)
                            return default
                        disk_entry["updated_at"] = time.time()
                        self._evict_if_needed()
                        self._memory[hashed] = disk_entry
                        return disk_entry.get("value")
                    except (OSError, json.JSONDecodeError) as exc:
                        logger.warning(f"Corrupt cache entry removed ({hashed[:12]}): {exc}")
                        path.unlink(missing_ok=True)

        return default

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """Store a value in memory (and optionally on disk) with TTL in seconds."""
        effective_ttl = self.default_ttl if ttl is None else int(ttl)
        now = time.time()
        expires_at = None if effective_ttl <= 0 else now + effective_ttl

        entry = {
            "key": key,
            "value": value,
            "created_at": now,
            "updated_at": now,
            "expires_at": expires_at,
        }

        hashed = self._normalize_key(key)
        with self._lock:
            self._evict_if_needed()
            self._memory[hashed] = entry

            if self.enable_disk:
                path = self._disk_path(hashed)
                try:
                    ensure_directory(self.cache_dir)
                    path.write_text(
                        json.dumps(entry, ensure_ascii=False),
                        encoding="utf-8",
                    )
                except (OSError, TypeError) as exc:
                    logger.warning(f"Disk cache write skipped for key '{key[:32]}': {exc}")

    def delete(self, key: str) -> bool:
        """Delete a cached entry from memory and disk."""
        hashed = self._normalize_key(key)
        removed = False
        with self._lock:
            if hashed in self._memory:
                del self._memory[hashed]
                removed = True
            if self.enable_disk:
                path = self._disk_path(hashed)
                if path.exists():
                    try:
                        path.unlink()
                        removed = True
                    except OSError as exc:
                        raise StorageError(
                            f"Failed to delete cache file: {path}",
                            details={"error": str(exc)},
                        ) from exc
        return removed

    def clear(self) -> None:
        """Clear all entries from memory and disk cache."""
        with self._lock:
            self._memory.clear()
            if self.enable_disk and self.cache_dir.is_dir():
                for item in self.cache_dir.glob("*.json"):
                    try:
                        item.unlink()
                    except OSError as exc:
                        logger.warning(f"Failed to remove cache file {item}: {exc}")

    def get_or_set(
        self,
        key: str,
        factory: Callable[[], Any],
        ttl: Optional[int] = None,
    ) -> Any:
        """Return cached value or compute, cache, and return factory()."""
        cached = self.get(key, default=_MISSING)
        if cached is not _MISSING:
            return cached
        value = factory()
        self.set(key, value, ttl=ttl)
        return value

    def stats(self) -> Dict[str, Any]:
        """Return basic cache statistics."""
        with self._lock:
            disk_count = (
                len(list(self.cache_dir.glob("*.json")))
                if self.enable_disk and self.cache_dir.is_dir()
                else 0
            )
            return {
                "memory_entries": len(self._memory),
                "max_memory_items": self.max_memory_items,
                "disk_enabled": self.enable_disk,
                "disk_entries": disk_count,
                "default_ttl": self.default_ttl,
                "cache_dir": str(self.cache_dir),
            }


_MISSING = object()

# Default shared cache manager instance
cache_manager = CacheManager()
