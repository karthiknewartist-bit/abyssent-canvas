"""Safe file I/O and storage management utilities for NEXORA-AI-STUDIO."""

import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from utils.exceptions import StorageError, ValidationError
from utils.logger import get_logger

logger = get_logger(__name__)

# Allowed file extensions by category
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".aac", ".flac", ".ogg", ".m4a"}
ALLOWED_SUBTITLE_EXTENSIONS = {".srt", ".vtt", ".ass", ".ssa"}
ALLOWED_TEXT_EXTENSIONS = {".txt", ".md", ".json", ".yaml", ".yml", ".csv"}

PathLike = Union[str, Path]


def sanitize_filename(filename: str) -> str:
    """Remove unsafe characters and path traversal segments from a filename."""
    name = Path(filename).name
    name = re.sub(r"[^a-zA-Z0-9._-]", "_", name)
    name = name.strip("._")
    if not name:
        raise ValidationError("Invalid or empty filename provided.")
    return name


def ensure_directory(directory: PathLike) -> Path:
    """Ensure a directory exists and return its Path object."""
    path = Path(directory)
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path
    except OSError as exc:
        logger.error(f"Failed to create directory {path}: {exc}")
        raise StorageError(f"Could not create directory: {path}", details={"error": str(exc)}) from exc


def resolve_safe_path(base_dir: PathLike, target_path: PathLike) -> Path:
    """Resolve a path inside base_dir and prevent path traversal attacks."""
    base = Path(base_dir).resolve()
    target = (base / target_path).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValidationError(
            "Access denied: path escapes the allowed directory.",
            details={"base_dir": str(base), "target_path": str(target_path)},
        ) from exc
    return target


def validate_extension(file_path: PathLike, allowed_extensions: set) -> Path:
    """Validate that a file has an allowed extension."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext not in {e.lower() for e in allowed_extensions}:
        raise ValidationError(
            f"Unsupported file extension: '{ext}'",
            details={"allowed": sorted(allowed_extensions)},
        )
    return path


def read_text(file_path: PathLike, encoding: str = "utf-8") -> str:
    """Read and return the contents of a text file."""
    path = Path(file_path)
    if not path.is_file():
        raise StorageError(f"File not found: {path}")
    try:
        return path.read_text(encoding=encoding)
    except OSError as exc:
        logger.error(f"Error reading text file {path}: {exc}")
        raise StorageError(f"Failed to read file: {path}", details={"error": str(exc)}) from exc


def write_text(file_path: PathLike, content: str, encoding: str = "utf-8") -> Path:
    """Write text content to a file, creating parent directories if needed."""
    path = Path(file_path)
    ensure_directory(path.parent)
    try:
        path.write_text(content, encoding=encoding)
        logger.debug(f"Wrote text file: {path}")
        return path
    except OSError as exc:
        logger.error(f"Error writing text file {path}: {exc}")
        raise StorageError(f"Failed to write file: {path}", details={"error": str(exc)}) from exc


def read_json(file_path: PathLike, default: Optional[Any] = None) -> Any:
    """Read and parse a JSON file. Returns default if file does not exist and default is given."""
    path = Path(file_path)
    if not path.is_file():
        if default is not None:
            return default
        raise StorageError(f"JSON file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.error(f"Error reading JSON file {path}: {exc}")
        raise StorageError(f"Failed to read JSON file: {path}", details={"error": str(exc)}) from exc


def write_json(file_path: PathLike, data: Any, indent: int = 2) -> Path:
    """Serialize data as formatted JSON and save it to disk."""
    path = Path(file_path)
    ensure_directory(path.parent)
    try:
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
        logger.debug(f"Wrote JSON file: {path}")
        return path
    except (TypeError, OSError) as exc:
        logger.error(f"Error writing JSON file {path}: {exc}")
        raise StorageError(f"Failed to write JSON file: {path}", details={"error": str(exc)}) from exc


def read_bytes(file_path: PathLike) -> bytes:
    """Read raw bytes from a file."""
    path = Path(file_path)
    if not path.is_file():
        raise StorageError(f"File not found: {path}")
    try:
        return path.read_bytes()
    except OSError as exc:
        logger.error(f"Error reading bytes from {path}: {exc}")
        raise StorageError(f"Failed to read binary file: {path}", details={"error": str(exc)}) from exc


def write_bytes(file_path: PathLike, data: bytes) -> Path:
    """Write raw bytes to a file, creating parent directories if needed."""
    path = Path(file_path)
    ensure_directory(path.parent)
    try:
        path.write_bytes(data)
        logger.debug(f"Wrote binary file: {path} ({len(data)} bytes)")
        return path
    except OSError as exc:
        logger.error(f"Error writing bytes to {path}: {exc}")
        raise StorageError(f"Failed to write binary file: {path}", details={"error": str(exc)}) from exc


def copy_file(src: PathLike, dst: PathLike, overwrite: bool = True) -> Path:
    """Copy a file from src to dst."""
    src_path = Path(src)
    dst_path = Path(dst)
    if not src_path.is_file():
        raise StorageError(f"Source file not found: {src_path}")
    if dst_path.exists() and not overwrite:
        raise StorageError(f"Destination file already exists: {dst_path}")
    ensure_directory(dst_path.parent)
    try:
        shutil.copy2(src_path, dst_path)
        logger.debug(f"Copied {src_path} -> {dst_path}")
        return dst_path
    except OSError as exc:
        logger.error(f"Failed to copy {src_path} to {dst_path}: {exc}")
        raise StorageError("File copy failed.", details={"error": str(exc)}) from exc


def delete_file(file_path: PathLike, missing_ok: bool = True) -> bool:
    """Delete a file from disk. Returns True if deleted, False if missing."""
    path = Path(file_path)
    if not path.exists():
        if missing_ok:
            return False
        raise StorageError(f"File not found for deletion: {path}")
    try:
        path.unlink()
        logger.debug(f"Deleted file: {path}")
        return True
    except OSError as exc:
        logger.error(f"Failed to delete file {path}: {exc}")
        raise StorageError(f"Failed to delete file: {path}", details={"error": str(exc)}) from exc


def list_files(
    directory: PathLike,
    extensions: Optional[set] = None,
    recursive: bool = False,
) -> List[Path]:
    """List files in a directory, optionally filtered by extension."""
    base = Path(directory)
    if not base.is_dir():
        return []
    pattern = "**/*" if recursive else "*"
    allowed = {e.lower() for e in extensions} if extensions else None
    results = []
    for item in base.glob(pattern):
        if item.is_file():
            if allowed is None or item.suffix.lower() in allowed:
                results.append(item)
    return sorted(results)


def get_file_size_mb(file_path: PathLike) -> float:
    """Return file size in megabytes."""
    path = Path(file_path)
    if not path.is_file():
        raise StorageError(f"File not found: {path}")
    return round(path.stat().st_size / (1024 * 1024), 4)
