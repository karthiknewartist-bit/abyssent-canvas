"""Input validation and sanitization utilities for NEXORA-AI-STUDIO."""

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from utils.exceptions import ValidationError
from utils.logger import get_logger

logger = get_logger(__name__)

_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
_PROVIDER_PATTERN = re.compile(r"^[a-z0-9_-]{2,32}$")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SCRIPT_TAG_PATTERN = re.compile(r"<\s*/?\s*script\b[^>]*>", re.IGNORECASE)
_INLINE_HANDLER_PATTERN = re.compile(r"\son[a-z]+\s*=", re.IGNORECASE)
_JAVASCRIPT_URI_PATTERN = re.compile(r"javascript\s*:", re.IGNORECASE)


def require_non_empty_str(
    value: Any,
    field_name: str = "value",
    max_length: Optional[int] = None,
    strip: bool = True,
) -> str:
    """Validate that value is a non-empty string within an optional length limit."""
    if not isinstance(value, str):
        raise ValidationError(
            f"'{field_name}' must be a string.",
            details={"field": field_name, "type": type(value).__name__},
        )
    text = value.strip() if strip else value
    if not text:
        raise ValidationError(
            f"'{field_name}' cannot be empty.",
            details={"field": field_name},
        )
    if max_length is not None and len(text) > max_length:
        raise ValidationError(
            f"'{field_name}' exceeds maximum length of {max_length} characters.",
            details={"field": field_name, "max_length": max_length, "length": len(text)},
        )
    return text


def sanitize_text(
    text: str,
    max_length: int = 10000,
    allow_newlines: bool = True,
    strip_html_threats: bool = True,
) -> str:
    """Clean control characters, normalize newlines, and optionally strip basic XSS vectors."""
    if not isinstance(text, str):
        raise ValidationError("Text input must be a string.")

    cleaned = _CONTROL_CHARS.sub("", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    if not allow_newlines:
        cleaned = re.sub(r"\s+", " ", cleaned)

    if strip_html_threats:
        cleaned = _SCRIPT_TAG_PATTERN.sub("", cleaned)
        cleaned = _INLINE_HANDLER_PATTERN.sub("", cleaned)
        cleaned = _JAVASCRIPT_URI_PATTERN.sub("", cleaned)

    cleaned = cleaned.strip()
    if max_length > 0 and len(cleaned) > max_length:
        raise ValidationError(
            f"Input exceeds maximum allowed length of {max_length} characters.",
            details={"max_length": max_length, "length": len(cleaned)},
        )
    return cleaned


def validate_identifier(value: str, field_name: str = "id") -> str:
    """Validate safe identifier strings (project IDs, asset IDs, slugs)."""
    text = require_non_empty_str(value, field_name=field_name, max_length=128)
    if not _ID_PATTERN.match(text):
        raise ValidationError(
            f"'{field_name}' contains invalid characters.",
            details={"field": field_name, "value": text},
        )
    return text


def validate_provider_name(provider: str) -> str:
    """Validate an AI or media provider name."""
    name = require_non_empty_str(provider, field_name="provider", max_length=32).lower()
    if not _PROVIDER_PATTERN.match(name):
        raise ValidationError(
            f"Invalid provider name: '{provider}'.",
            details={"provider": provider},
        )
    return name


def validate_choice(
    value: Any,
    allowed: Iterable[str],
    field_name: str = "choice",
    case_sensitive: bool = False,
) -> str:
    """Validate that value matches one of the allowed choices."""
    text = require_non_empty_str(value, field_name=field_name, max_length=128)
    allowed_list = list(allowed)
    if case_sensitive:
        if text not in allowed_list:
            raise ValidationError(
                f"Invalid '{field_name}': '{text}'.",
                details={"field": field_name, "allowed": allowed_list},
            )
        return text

    lowered_map = {item.lower(): item for item in allowed_list}
    matched = lowered_map.get(text.lower())
    if matched is None:
        raise ValidationError(
            f"Invalid '{field_name}': '{text}'.",
            details={"field": field_name, "allowed": allowed_list},
        )
    return matched


def validate_int_range(
    value: Any,
    field_name: str,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    """Validate an integer (excluding booleans) within optional min/max bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(
            f"'{field_name}' must be an integer.",
            details={"field": field_name, "type": type(value).__name__},
        )
    if min_value is not None and value < min_value:
        raise ValidationError(
            f"'{field_name}' must be >= {min_value}.",
            details={"field": field_name, "min": min_value, "value": value},
        )
    if max_value is not None and value > max_value:
        raise ValidationError(
            f"'{field_name}' must be <= {max_value}.",
            details={"field": field_name, "max": max_value, "value": value},
        )
    return value


def validate_dimensions(
    width: Any,
    height: Any,
    min_dim: int = 64,
    max_dim: int = 8192,
) -> Tuple[int, int]:
    """Validate image or video frame dimensions."""
    w = validate_int_range(width, "width", min_value=min_dim, max_value=max_dim)
    h = validate_int_range(height, "height", min_value=min_dim, max_value=max_dim)
    return w, h


def validate_string_list(
    values: Any,
    field_name: str = "items",
    max_items: int = 100,
    max_item_length: int = 256,
    allow_empty: bool = True,
) -> List[str]:
    """Validate a list/sequence of non-empty strings."""
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValidationError(
            f"'{field_name}' must be a list of strings.",
            details={"field": field_name, "type": type(values).__name__},
        )
    if not allow_empty and len(values) == 0:
        raise ValidationError(f"'{field_name}' cannot be empty.", details={"field": field_name})
    if len(values) > max_items:
        raise ValidationError(
            f"'{field_name}' exceeds maximum of {max_items} items.",
            details={"field": field_name, "max_items": max_items, "count": len(values)},
        )
    return [
        require_non_empty_str(item, field_name=f"{field_name}[]", max_length=max_item_length)
        for item in values
    ]


def validate_payload_keys(
    payload: Dict[str, Any],
    required_keys: Set[str],
    allowed_keys: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Validate required and allowed keys in a dictionary payload."""
    if not isinstance(payload, dict):
        raise ValidationError("Payload must be a JSON object/dictionary.")
    missing = required_keys - set(payload.keys())
    if missing:
        raise ValidationError(
            "Missing required fields.",
            details={"missing_keys": sorted(missing)},
        )
    if allowed_keys is not None:
        extra = set(payload.keys()) - allowed_keys
        if extra:
            raise ValidationError(
                "Unexpected fields in payload.",
                details={"extra_keys": sorted(extra)},
            )
    return payload
