"""
NEXORA-AI-STUDIO - Main Entry Point (main.py)

This module serves as the primary entry point for launching the NEXORA AI Studio
application. It handles:
- Environment & configuration loading
- Directory verification (storage, logs, exports)
- Core logging initialization
- Graceful startup and shutdown of the application server (app.py)
- Comprehensive error handling for startup diagnostics
"""

import os
import sys
import logging
from pathlib import Path
from typing import List


# ------------------------------------------------------------------------------
# 1. Directory Initialization & Verification
# ------------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent

REQUIRED_DIRECTORIES: List[str] = [
    "logs",
    "storage/projects",
    "storage/characters",
    "storage/artwork",
    "storage/videos",
    "storage/subtitles",
    "storage/exports",
]


def ensure_directories() -> None:
    """
    Ensures all required runtime directories exist before the application starts.
    Creates missing directories safely.
    """
    for rel_path in REQUIRED_DIRECTORIES:
        dir_path = BASE_DIR / rel_path
        try:
            dir_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"[CRITICAL] Failed to create directory '{dir_path}': {exc}", file=sys.stderr)
            raise


# ------------------------------------------------------------------------------
# 2. Logging Configuration
# ------------------------------------------------------------------------------
def setup_logging() -> logging.Logger:
    """
    Configures root logging to output both to the console and to a persistent
    log file inside the `logs/` directory.
    """
    log_file = BASE_DIR / "logs" / "nexora_studio.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    return logging.getLogger("NEXORA.Main")


# ------------------------------------------------------------------------------
# 3. Environment & Config Loader
# ------------------------------------------------------------------------------
def load_environment(logger: logging.Logger) -> None:
    """
    Attempts to load environment variables from a `.env` file if python-dotenv
    is installed. Logs a clear message if `.env` is missing.
    """
    env_path = BASE_DIR / ".env"
    try:
        from dotenv import load_dotenv  # type: ignore

        if env_path.exists():
            load_dotenv(dotenv_path=env_path)
            logger.info("Loaded environment variables from .env")
        else:
            logger.warning(".env file not found. Using system environment variables / defaults.")
    except ImportError:
        logger.warning("python-dotenv is not installed. Skipping .env file loading.")


def load_config(logger: logging.Logger) -> dict:
    """
    Loads runtime settings from environment variables or config.py if available.
    """
    host = os.getenv("APP_HOST", "0.0.0.0")
    port_str = os.getenv("APP_PORT", "8000")
    debug = os.getenv("APP_DEBUG", "false").lower() in ("true", "1", "yes")

    try:
        port = int(port_str)
    except ValueError:
        logger.warning(f"Invalid APP_PORT '{port_str}'. Falling back to default 8000.")
        port = 8000

    # Optional override from config.py if already uploaded
    try:
        import config  # type: ignore

        host = getattr(config, "HOST", host)
        port = getattr(config, "PORT", port)
        debug = getattr(config, "DEBUG", debug)
        logger.info("Loaded configuration overrides from config.py")
    except ImportError:
        logger.info("config.py not found yet; using environment/default settings.")
    except Exception as exc:
        logger.error(f"Error while reading config.py: {exc}")

    return {"host": host, "port": port, "debug": debug}


# ------------------------------------------------------------------------------
# 4. Application Runner
# ------------------------------------------------------------------------------
def start_application(settings: dict, logger: logging.Logger) -> None:
    """
    Imports and launches the application defined in `app.py`.
    Supports common Python frameworks (FastAPI/ASGI via uvicorn, Flask, or a custom `run()`/`main()` function).
    """
    logger.info("Starting NEXORA-AI-STUDIO...")

    try:
        import app as app_module  # type: ignore
    except ImportError as exc:
        logger.error(f"Could not import app.py: {exc}")
        raise

    # Case 1: app.py exposes a custom main() or run() function
    if hasattr(app_module, "main") and callable(app_module.main):
        logger.info("Executing app.main()...")
        app_module.main()
        return

    if hasattr(app_module, "run") and callable(app_module.run):
        logger.info("Executing app.run()...")
        app_module.run()
        return

    # Case 2: app.py exposes an ASGI/WSGI `app` object
    if hasattr(app_module, "app"):
        app_instance = app_module.app

        # Try launching via Uvicorn (FastAPI / Starlette)
        try:
            import uvicorn  # type: ignore

            logger.info(
                f"Launching ASGI server at http://{settings['host']}:{settings['port']} "
                f"(debug={settings['debug']})"
            )
            uvicorn.run(
                app_instance,
                host=settings["host"],
                port=settings["port"],
                reload=settings["debug"],
            )
            return
        except ImportError:
            logger.info("uvicorn not installed; checking if app supports .run() (e.g., Flask).")

        # Fallback for Flask-like apps
        if hasattr(app_instance, "run") and callable(app_instance.run):
            logger.info(
                f"Launching WSGI server at http://{settings['host']}:{settings['port']} "
                f"(debug={settings['debug']})"
            )
            app_instance.run(
                host=settings["host"],
                port=settings["port"],
                debug=settings["debug"],
            )
            return

    logger.warning(
        "app.py was imported, but no callable main(), run(), or compatible `app` instance was found."
    )


# ------------------------------------------------------------------------------
# 5. Main Execution Block
# ------------------------------------------------------------------------------
def main() -> int:
    """
    Coordinates directory setup, logging, configuration loading, and server startup.
    Returns exit code 0 on clean shutdown, 1 on failure.
    """
    try:
        ensure_directories()
        logger = setup_logging()
        logger.info("=" * 60)
        logger.info("NEXORA-AI-STUDIO Boot Sequence Initiated")
        logger.info("=" * 60)

        load_environment(logger)
        settings = load_config(logger)
        start_application(settings, logger)

        logger.info("NEXORA-AI-STUDIO shut down cleanly.")
        return 0

    except KeyboardInterrupt:
        print("\n[INFO] Shutdown requested by user (KeyboardInterrupt). Exiting gracefully.")
        return 0
    except Exception as exc:
        print(f"[FATAL] NEXORA-AI-STUDIO failed to start: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
