from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.config import settings
from app.core.security import (
    SecurityValidationError,
    generate_stored_filename,
    safe_resolve_path,
    validate_file_size,
    validate_model_filename,
)
from app.database.repository import (
    create_model_record,
    delete_model_record,
    get_model_by_id,
    list_models,
)
from app.schemas.models import ArchitectureInfo, ModelDetailResponse, ModelSummary
from app.services.model_analyzer import analyze_loaded_model
from app.services.model_loader import (
    ModelLoadError,
    list_supported_architectures,
    load_pytorch_model,
)

router = APIRouter(prefix="/models", tags=["models"])

CHUNK_SIZE = 1024 * 1024  # 1 MB


@router.get("/architectures", response_model=list[ArchitectureInfo])
def get_supported_architectures() -> list[ArchitectureInfo]:
    """List supported model architectures for state_dict loading."""
    return [ArchitectureInfo(**item) for item in list_supported_architectures()]


@router.get("", response_model=list[ModelSummary])
def get_models() -> list[ModelSummary]:
    """List all uploaded neural network models."""
    return [ModelSummary(**item) for item in list_models()]


@router.post("/upload", response_model=ModelDetailResponse, status_code=201)
async def upload_model(
    file: UploadFile = File(...),
    name: str | None = Form(None),
    architecture: str | None = Form(None),
) -> ModelDetailResponse:
    """Upload, validate, safely load, and automatically analyze a PyTorch model."""
    try:
        clean_filename = validate_model_filename(file.filename)
    except SecurityValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    settings.ensure_directories()
    stored_name = generate_stored_filename(clean_filename)
    dest_path = safe_resolve_path(settings.UPLOAD_DIR, stored_name)

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    total_written = 0

    try:
        with dest_path.open("wb") as out_file:
            while True:
                chunk = await file.read(CHUNK_SIZE)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise SecurityValidationError(
                        f"File exceeds maximum upload size of {settings.MAX_UPLOAD_SIZE_MB} MB."
                    )
                out_file.write(chunk)

        validate_file_size(total_written)
        arch_hint = architecture.strip() if architecture and architecture.strip() else None
        display_name = name.strip() if name and name.strip() else Path(clean_filename).stem

        loaded = load_pytorch_model(dest_path, architecture=arch_hint)
        analysis = analyze_loaded_model(
            loaded=loaded,
            model_name=display_name,
            file_size_bytes=total_written,
        )

        record = create_model_record(
            name=display_name,
            filename=clean_filename,
            file_path=str(dest_path),
            file_size_bytes=total_written,
            architecture=analysis["architecture"],
            total_params=analysis["total_parameters"],
            trainable_params=analysis["trainable_parameters"],
            non_trainable_params=analysis["non_trainable_parameters"],
            num_layers=analysis["num_layers"],
            analysis=analysis,
        )
        return ModelDetailResponse(**record)

    except (SecurityValidationError, ModelLoadError) as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Unexpected upload error: {exc}") from exc
    finally:
        await file.close()


@router.get("/{model_id}", response_model=ModelDetailResponse)
def get_model_detail(model_id: int) -> ModelDetailResponse:
    """Fetch metadata and architecture analysis for a specific model."""
    record = get_model_by_id(model_id, include_analysis=True)
    if record is None:
        raise HTTPException(status_code=404, detail="Model not found.")
    return ModelDetailResponse(**record)


@router.delete("/{model_id}")
def delete_model(model_id: int) -> dict[str, str]:
    """Delete an uploaded model from SQLite and managed storage."""
    stored_path = delete_model_record(model_id)
    if stored_path is None:
        raise HTTPException(status_code=404, detail="Model not found.")

    try:
        resolved = safe_resolve_path(settings.UPLOAD_DIR, stored_path)
        resolved.unlink(missing_ok=True)
    except SecurityValidationError:
        pass

    return {"status": "deleted", "model_id": str(model_id)}
