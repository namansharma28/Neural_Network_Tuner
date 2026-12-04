import torch
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.core.config import settings
from app.core.security import safe_resolve_path
from app.database.repository import get_experiment_by_id, list_experiments
from app.services.model_loader import list_supported_architectures
from app.services.report_generator import (
    generate_all_experiments_csv,
    generate_experiment_csv,
    generate_experiment_pdf,
)

router = APIRouter(tags=["reports"])


@router.get("/reports/summary/csv")
def download_all_experiments_csv() -> FileResponse:
    """Export a CSV summary of all optimization experiments."""
    settings.ensure_directories()
    out_path = safe_resolve_path(settings.REPORTS_DIR, "all_experiments_summary.csv")
    experiments = list_experiments()
    generate_all_experiments_csv(experiments, out_path)
    return FileResponse(
        path=str(out_path),
        filename="neural_network_tuner_experiments.csv",
        media_type="text/csv",
    )


@router.get("/reports/{experiment_id}/csv")
def download_experiment_csv(experiment_id: int) -> FileResponse:
    """Generate and download a CSV report for a single experiment."""
    exp = get_experiment_by_id(experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    settings.ensure_directories()
    out_path = safe_resolve_path(settings.REPORTS_DIR, f"experiment_{experiment_id}_report.csv")
    generate_experiment_csv(exp, out_path)
    return FileResponse(
        path=str(out_path),
        filename=f"experiment_{experiment_id}_report.csv",
        media_type="text/csv",
    )


@router.get("/reports/{experiment_id}/pdf")
def download_experiment_pdf(experiment_id: int) -> FileResponse:
    """Generate and download a PDF report for a single experiment."""
    exp = get_experiment_by_id(experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")

    settings.ensure_directories()
    out_path = safe_resolve_path(settings.REPORTS_DIR, f"experiment_{experiment_id}_report.pdf")
    generate_experiment_pdf(exp, out_path)
    return FileResponse(
        path=str(out_path),
        filename=f"experiment_{experiment_id}_report.pdf",
        media_type="application/pdf",
    )


@router.get("/settings")
def get_system_settings() -> dict[str, object]:
    """Return runtime backend configuration and hardware capabilities."""
    cuda_available = torch.cuda.is_available()
    return {
        "app_name": settings.APP_NAME,
        "app_version": settings.APP_VERSION,
        "max_upload_size_mb": settings.MAX_UPLOAD_SIZE_MB,
        "allowed_extensions": list(settings.ALLOWED_EXTENSIONS),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "supported_architectures": list_supported_architectures(),
    }
