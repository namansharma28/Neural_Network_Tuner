from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.core.security import SecurityValidationError, safe_resolve_path
from app.database.repository import (
    get_model_by_id,
    get_model_internal_path,
    update_model_analysis,
)
from app.schemas.models import AnalyzeRequest, ModelAnalysisResponse, ModelDetailResponse
from app.services.model_analyzer import analyze_loaded_model
from app.services.model_loader import ModelLoadError, load_pytorch_model

router = APIRouter(prefix="/analysis", tags=["analysis"])


@router.get("/{model_id}", response_model=ModelAnalysisResponse)
def get_model_analysis(model_id: int) -> ModelAnalysisResponse:
    """Return the stored architecture analysis for a model."""
    record = get_model_by_id(model_id, include_analysis=True)
    if record is None:
        raise HTTPException(status_code=404, detail="Model not found.")
    if record["analysis"] is None:
        raise HTTPException(status_code=404, detail="Analysis not available for this model.")
    return ModelAnalysisResponse(**record["analysis"])


@router.post("/{model_id}", response_model=ModelDetailResponse)
def run_model_analysis(model_id: int, payload: AnalyzeRequest | None = None) -> ModelDetailResponse:
    """Re-run architecture analysis for an uploaded model (optionally with an architecture hint)."""
    record = get_model_by_id(model_id, include_analysis=False)
    internal_path = get_model_internal_path(model_id)
    if record is None or internal_path is None:
        raise HTTPException(status_code=404, detail="Model not found.")

    try:
        model_path = safe_resolve_path(settings.UPLOAD_DIR, internal_path)
        arch_hint = payload.architecture.strip() if payload and payload.architecture else None
        loaded = load_pytorch_model(model_path, architecture=arch_hint)
        analysis = analyze_loaded_model(
            loaded=loaded,
            model_name=record["name"],
            file_size_bytes=record["file_size_bytes"],
        )
    except (SecurityValidationError, ModelLoadError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    updated = update_model_analysis(
        model_id,
        architecture=analysis["architecture"],
        total_params=analysis["total_parameters"],
        trainable_params=analysis["trainable_parameters"],
        non_trainable_params=analysis["non_trainable_parameters"],
        num_layers=analysis["num_layers"],
        analysis=analysis,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Model not found.")
    return ModelDetailResponse(**updated)
