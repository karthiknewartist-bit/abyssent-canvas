import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

try:
    from config import settings
    DEFAULT_LOG_DIR = settings.LOGS_DIR
    DEFAULT_DEBUG = settings.DEBUG
    DEFAULT_APP_NAME = settings.APP_NAME
except Exception:
    DEFAULT_LOG_DIR = Path("logs")
    DEFAULT_DEBUG = True
    DEFAULT_APP_NAME = "NEXORA-AI-STUDIO"

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str = DEFAULT_APP_NAME,
    log_file: Optional[str] = "nexora.log",
    level: Optional[int] = None,
    max_bytes: int = 5 * 1024 * 1024,  # 5 MB
    backup_count: int = 5,
) -> logging.Logger:
    """Create and return a configured logger with console and rotating file handlers."""
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    if level is None:
        level = logging.DEBUG if DEFAULT_DEBUG else logging.INFO

    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Rotating file handler
    if log_file:
        try:
            DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)
            file_path = DEFAULT_LOG_DIR / log_file
            file_handler = RotatingFileHandler(
                filename=file_path,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError as exc:
            logger.warning(f"Failed to initialize file logger at {DEFAULT_LOG_DIR}: {exc}")

    return logger


# Default application logger instance
logger = get_logger()
