from pathlib import Path
from typing import Any
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.config import settings
from app.core.security import SecurityValidationError, safe_resolve_path, validate_file_size
from app.services.fine_tuning import FineTuningError, _load_user_dataset

router = APIRouter(prefix="/datasets", tags=["datasets"])

ALLOWED_DATASET_EXTENSIONS = (".npz", ".pt", ".pth")
CHUNK_SIZE = 1024 * 1024


@router.get("")
def list_uploaded_datasets() -> list[dict[str, Any]]:
    """List user-uploaded fine-tuning datasets in managed storage."""
    settings.ensure_directories()
    items: list[dict[str, Any]] = []
    for path in sorted(settings.DATASETS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if path.is_file() and path.suffix.lower() in ALLOWED_DATASET_EXTENSIONS:
            items.append(
                {
                    "filename": path.name,
                    "size_bytes": path.stat().st_size,
                }
            )
    return items


@router.post("/upload", status_code=201)
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload and validate a .npz or .pt/.pth dataset containing X and y tensors."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Dataset filename cannot be empty.")

    clean_name = Path(file.filename).name
    ext = Path(clean_name).suffix.lower()
    if ext not in ALLOWED_DATASET_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported dataset extension '{ext}'. Allowed: .npz, .pt, .pth",
        )

    settings.ensure_directories()
    stem = Path(clean_name).stem[:40].replace(" ", "_")
    stored_name = f"{stem}_{uuid.uuid4().hex[:8]}{ext}"
    dest_path = safe_resolve_path(settings.DATASETS_DIR, stored_name)

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    total_written = 0

    try:
        with dest_path.open("wb") as out:
            while True:
                chunk = await file.read(CHUNK_SIZE)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise SecurityValidationError(
                        f"Dataset exceeds max size of {settings.MAX_UPLOAD_SIZE_MB} MB."
                    )
                out.write(chunk)

        validate_file_size(total_written)
        dataset = _load_user_dataset(dest_path)
        sample_x, _ = dataset[0]
        return {
            "filename": stored_name,
            "original_name": clean_name,
            "size_bytes": total_written,
            "num_samples": len(dataset),
            "sample_shape": list(sample_x.shape),
        }
    except (SecurityValidationError, FineTuningError, Exception) as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()
