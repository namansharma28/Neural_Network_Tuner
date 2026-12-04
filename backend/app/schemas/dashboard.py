from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    database: str


class RecentExperimentItem(BaseModel):
    id: int
    model_id: int
    model_name: str
    technique: str
    status: str
    size_reduction_pct: float | None = None
    created_at: str


class DashboardSummaryResponse(BaseModel):
    total_models: int
    total_experiments: int
    successful_experiments: int
    avg_size_reduction_pct: float
    recent_experiments: list[RecentExperimentItem]
