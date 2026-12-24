import os
from pathlib import Path
from typing import List


class Settings:
    """Central configuration for NEXORA-AI-STUDIO."""

    # Base paths
    BASE_DIR: Path = Path(__file__).resolve().parent
    STORAGE_DIR: Path = Path(os.getenv("STORAGE_DIR", BASE_DIR / "storage"))
    LOGS_DIR: Path = Path(os.getenv("LOGS_DIR", BASE_DIR / "logs"))

    # Application
    APP_NAME: str = os.getenv("APP_NAME", "NEXORA-AI-STUDIO")
    APP_ENV: str = os.getenv("APP_ENV", "development")
    DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    # AI Providers
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    DEFAULT_AI_PROVIDER: str = os.getenv("DEFAULT_AI_PROVIDER", "gemini")
    DEFAULT_TEXT_MODEL: str = os.getenv("DEFAULT_TEXT_MODEL", "gemini-2.5-flash")
    REQUEST_TIMEOUT_SECONDS: int = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "60"))
    MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "3"))

    # Database
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", f"sqlite:///{(STORAGE_DIR / 'nexora.db').as_posix()}"
    )

    # Security & Uploads
    SECRET_KEY: str = os.getenv("SECRET_KEY", "change-me-in-production")
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "100"))
    ALLOWED_ORIGINS: List[str] = [
        origin.strip()
        for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",")
        if origin.strip()
    ]

    # Storage sub-directories
    PROJECTS_DIR: Path = STORAGE_DIR / "projects"
    CHARACTERS_DIR: Path = STORAGE_DIR / "characters"
    ARTWORK_DIR: Path = STORAGE_DIR / "artwork"
    VIDEOS_DIR: Path = STORAGE_DIR / "videos"
    SUBTITLES_DIR: Path = STORAGE_DIR / "subtitles"
    EXPORTS_DIR: Path = STORAGE_DIR / "exports"

    @classmethod
    def ensure_directories(cls) -> None:
        """Create required storage and log directories if they do not exist."""
        directories = [
            cls.LOGS_DIR,
            cls.PROJECTS_DIR,
            cls.CHARACTERS_DIR,
            cls.ARTWORK_DIR,
            cls.VIDEOS_DIR,
            cls.SUBTITLES_DIR,
            cls.EXPORTS_DIR,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
