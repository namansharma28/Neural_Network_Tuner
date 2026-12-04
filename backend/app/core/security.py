import uuid
from pathlib import Path

from app.core.config import settings


class SecurityValidationError(ValueError):
    """Raised when an uploaded file or path fails security validation."""


def validate_model_filename(filename: str | None) -> str:
    """Validate and sanitize an uploaded model filename."""
    if not filename or not filename.strip():
        raise SecurityValidationError("Filename cannot be empty.")

    clean_name = Path(filename).name
    if clean_name in {".", ".."} or "/" in clean_name or "\\" in clean_name:
        raise SecurityValidationError("Invalid filename.")

    ext = Path(clean_name).suffix.lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        allowed = ", ".join(settings.ALLOWED_EXTENSIONS)
        raise SecurityValidationError(f"Unsupported file extension '{ext}'. Allowed: {allowed}")

    return clean_name


def validate_file_size(size_bytes: int) -> None:
    """Validate that uploaded file size is non-empty and within configured limits."""
    if size_bytes <= 0:
        raise SecurityValidationError("Uploaded file is empty.")

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if size_bytes > max_bytes:
        raise SecurityValidationError(
            f"File size ({size_bytes / (1024 * 1024):.1f} MB) exceeds maximum limit of "
            f"{settings.MAX_UPLOAD_SIZE_MB} MB."
        )


def generate_stored_filename(original_filename: str) -> str:
    """Generate a collision-free filename preserving the validated extension."""
    ext = Path(original_filename).suffix.lower()
    return f"{uuid.uuid4().hex}{ext}"


def safe_resolve_path(base_dir: Path, target_path: str | Path) -> Path:
    """Resolve a path and ensure it stays strictly inside base_dir."""
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / Path(target_path).name).resolve() if not Path(target_path).is_absolute() else Path(target_path).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise SecurityValidationError("Access outside managed storage directory is forbidden.")
    return candidate
