"""General-purpose helper utilities for NEXORA-AI-STUDIO."""

import hashlib
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, TypeVar

T = TypeVar("T")


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def generate_id(prefix: str = "nx") -> str:
    """Generate a short, readable unique identifier with an optional prefix."""
    clean_prefix = re.sub(r"[^a-zA-Z0-9_-]", "", prefix) or "nx"
    return f"{clean_prefix}_{uuid.uuid4().hex[:12]}"


def compute_sha256(content: str | bytes) -> str:
    """Compute the SHA-256 hex digest of a string or bytes payload."""
    data = content.encode("utf-8") if isinstance(content, str) else content
    return hashlib.sha256(data).hexdigest()


def slugify(text: str, max_length: int = 64) -> str:
    """Convert text into a lowercase URL/filename-safe slug."""
    value = text.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = value.strip("-")
    if not value:
        value = "item"
    return value[:max_length].rstrip("-")


def truncate_text(text: str, max_length: int = 500, suffix: str = "...") -> str:
    """Truncate text cleanly to max_length characters."""
    if max_length <= 0:
        return ""
    if len(text) <= max_length:
        return text
    cut = max(0, max_length - len(suffix))
    return text[:cut].rstrip() + suffix


def chunk_list(items: List[T], chunk_size: int) -> List[List[T]]:
    """Split a list into sequential chunks of size chunk_size."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    result: Dict[str, Any] = dict(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge_dicts(result[key], value)
        else:
            result[key] = value
    return result


def mask_secret(secret: Optional[str], visible_chars: int = 4) -> str:
    """Mask API keys or secrets for safe logging."""
    if not secret:
        return ""
    if len(secret) <= visible_chars:
        return "*" * len(secret)
    return f"{secret[:visible_chars]}{'*' * (len(secret) - visible_chars)}"


def normalize_whitespace(text: str) -> str:
    """Collapse repeated horizontal spaces and normalize line endings."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    return re.sub(r"\n{3,}", "\n\n", normalized).strip()


def unique_preserve_order(items: Iterable[T]) -> List[T]:
    """Return unique elements from an iterable while preserving order."""
    seen = set()
    output: List[T] = []
    for item in items:
        key = repr(item)
        if key not in seen:
            seen.add(key)
            output.append(item)
    return output
