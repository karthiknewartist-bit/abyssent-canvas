"""Custom exception hierarchy for NEXORA-AI-STUDIO."""

from typing import Any, Dict, Optional


class NexoraError(Exception):
    """Base exception for all NEXORA-AI-STUDIO errors."""

    def __init__(
        self,
        message: str,
        code: str = "NEXORA_ERROR",
        status_code: int = 500,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the exception into a structured JSON-friendly dictionary."""
        return {
            "error": self.code,
            "message": self.message,
            "status_code": self.status_code,
            "details": self.details,
        }


class ConfigurationError(NexoraError):
    """Raised when application configuration or environment variables are invalid."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message, code="CONFIG_ERROR", status_code=500, details=details)


class ValidationError(NexoraError):
    """Raised when user input or payload validation fails."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message, code="VALIDATION_ERROR", status_code=400, details=details)


class SecurityError(NexoraError):
    """Raised on security violations (unauthorized access, unsafe URL/file, etc.)."""

    def __init__(
        self,
        message: str,
        status_code: int = 403,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message, code="SECURITY_ERROR", status_code=status_code, details=details)


class AIProviderError(NexoraError):
    """Raised when an AI provider (Gemini, OpenAI, etc.) fails or times out."""

    def __init__(
        self,
        message: str,
        provider: Optional[str] = None,
        status_code: int = 502,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload = dict(details or {})
        if provider:
            payload["provider"] = provider
        super().__init__(
            message,
            code="AI_PROVIDER_ERROR",
            status_code=status_code,
            details=payload,
        )


class RateLimitError(AIProviderError):
    """Raised when an AI provider or API rate limit is exceeded."""

    def __init__(
        self,
        message: str = "Rate limit exceeded.",
        provider: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=429,
            details=details,
        )
        self.code = "RATE_LIMIT_ERROR"


class DatabaseError(NexoraError):
    """Raised when a database connection, query, or migration fails."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message, code="DATABASE_ERROR", status_code=500, details=details)


class MediaProcessingError(NexoraError):
    """Raised when image, audio, subtitle, or video processing fails."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message, code="MEDIA_PROCESSING_ERROR", status_code=500, details=details)


class StorageError(NexoraError):
    """Raised when file storage read/write/export operations fail."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message, code="STORAGE_ERROR", status_code=500, details=details)


class NotFoundError(NexoraError):
    """Raised when a requested project, asset, character, or record is not found."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message, code="NOT_FOUND", status_code=404, details=details)
