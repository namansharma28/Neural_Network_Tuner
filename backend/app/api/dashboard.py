from fastapi import APIRouter

from app.database.repository import get_dashboard_summary
from app.schemas.dashboard import DashboardSummaryResponse

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@router.get("/summary", response_model=DashboardSummaryResponse)
def dashboard_summary() -> DashboardSummaryResponse:
    """Return aggregate model and experiment metrics from SQLite."""
    summary = get_dashboard_summary()
    return DashboardSummaryResponse(**summary)
