from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.core.security import SecurityValidationError, safe_resolve_path
from app.database.repository import (
    get_model_by_id,
    get_model_internal_path,
    get_model_profile,
    save_model_profile,
)
from app.schemas.benchmarking import ProfileRequest, ProfileResponse
from app.services.model_loader import ModelLoadError, SUPPORTED_ARCHITECTURES, load_pytorch_model
from app.services.profiler import ProfilingError, profile_loaded_model

router = APIRouter(prefix="/benchmarking", tags=["benchmarking"])


@router.get("/{model_id}", response_model=ProfileResponse)
def get_stored_profile(model_id: int) -> ProfileResponse:
    """Return the latest stored performance profile for a model."""
    record = get_model_by_id(model_id, include_analysis=False)
    if record is None:
        raise HTTPException(status_code=404, detail="Model not found.")

    profile = get_model_profile(model_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="No performance profile recorded yet for this model.")
    return ProfileResponse(**profile)


@router.post("/{model_id}", response_model=ProfileResponse)
def run_model_profile(model_id: int, payload: ProfileRequest | None = None) -> ProfileResponse:
    """Run controlled inference profiling on a model and store the results."""
    record = get_model_by_id(model_id, include_analysis=False)
    internal_path = get_model_internal_path(model_id)
    if record is None or internal_path is None:
        raise HTTPException(status_code=404, detail="Model not found.")

    req = payload or ProfileRequest()
    arch = record["architecture"] if record["architecture"] in SUPPORTED_ARCHITECTURES else None

    try:
        model_path = safe_resolve_path(settings.UPLOAD_DIR, internal_path)
        loaded = load_pytorch_model(model_path, architecture=arch)
        profile = profile_loaded_model(
            loaded,
            file_size_bytes=record["file_size_bytes"],
            input_shape=req.input_shape,
            warmup_runs=req.warmup_runs,
            benchmark_runs=req.benchmark_runs,
            device_preference=req.device,
        )
    except (SecurityValidationError, ModelLoadError, ProfilingError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    save_model_profile(model_id, profile)
    return ProfileResponse(**profile)
