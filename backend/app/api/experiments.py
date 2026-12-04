from typing import Any

from fastapi import APIRouter, HTTPException, Query

from app.core.config import settings
from app.core.security import SecurityValidationError, safe_resolve_path
from app.database.repository import (
    delete_experiment_record,
    get_experiment_by_id,
    list_experiments,
)
from app.schemas.optimization import ExperimentResponse
from app.services.evaluation import build_experiment_comparison

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.get("", response_model=list[ExperimentResponse])
def get_all_experiments(
    model_id: int | None = Query(default=None),
    status: str | None = Query(default=None),
) -> list[ExperimentResponse]:
    """List optimization experiments with optional model_id and status filters."""
    return [
        ExperimentResponse(**item)
        for item in list_experiments(model_id=model_id, status=status)
    ]


@router.get("/{experiment_id}/compare")
def compare_experiment(experiment_id: int) -> dict[str, Any]:
    """Return before-and-after comparison metrics for a completed experiment."""
    exp = get_experiment_by_id(experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    if exp["status"] != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Cannot compare experiment in '{exp['status']}' state.",
        )
    return build_experiment_comparison(exp)


@router.delete("/{experiment_id}")
def delete_experiment(experiment_id: int) -> dict[str, str]:
    """Delete an experiment record and remove its optimized model artifact if present."""
    existed, artifact_path = delete_experiment_record(experiment_id)
    if not existed:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    if artifact_path:
        try:
            resolved = safe_resolve_path(settings.OPTIMIZED_DIR, artifact_path)
            resolved.unlink(missing_ok=True)
        except SecurityValidationError:
            pass

    return {"status": "deleted", "experiment_id": str(experiment_id)}
