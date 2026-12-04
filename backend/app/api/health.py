from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.database.connection import db_session
from app.schemas.dashboard import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Verify API and SQLite database connectivity."""
    try:
        with db_session() as conn:
            conn.execute("SELECT 1").fetchone()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc

    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        database="connected",
    )
