from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.analysis import router as analysis_router
from app.api.benchmarking import router as benchmarking_router
from app.api.dashboard import router as dashboard_router
from app.api.datasets import router as datasets_router
from app.api.experiments import router as experiments_router
from app.api.health import router as health_router
from app.api.models import router as models_router
from app.api.optimization import router as optimization_router
from app.api.reports import router as reports_router
from app.core.config import settings
from app.database.connection import init_db


import utils.transport
import utils.session
@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialize storage directories and SQLite database on startup."""
    settings.ensure_directories()
    init_db()
    yield


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health_router, prefix=settings.API_PREFIX)
    application.include_router(dashboard_router, prefix=settings.API_PREFIX)
    application.include_router(models_router, prefix=settings.API_PREFIX)
    application.include_router(analysis_router, prefix=settings.API_PREFIX)
    application.include_router(benchmarking_router, prefix=settings.API_PREFIX)
    application.include_router(optimization_router, prefix=settings.API_PREFIX)
    application.include_router(experiments_router, prefix=settings.API_PREFIX)
    application.include_router(reports_router, prefix=settings.API_PREFIX)
    application.include_router(datasets_router, prefix=settings.API_PREFIX)

    return application


app = create_app()
