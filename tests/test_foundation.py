from pathlib import Path
import sys

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.database.connection import init_db
from app.main import create_app


def test_health_and_dashboard_summary(tmp_path: Path, monkeypatch) -> None:
    """Verify health endpoint and SQLite-backed dashboard summary return real data."""
    test_db = tmp_path / "test_nntuner.db"
    monkeypatch.setattr(settings, "DATABASE_PATH", test_db)
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "OPTIMIZED_DIR", tmp_path / "optimized_models")
    monkeypatch.setattr(settings, "REPORTS_DIR", tmp_path / "reports")

    init_db(test_db)
    app = create_app()

    with TestClient(app) as client:
        health_res = client.get("/api/health")
        assert health_res.status_code == 200
        health_data = health_res.json()
        assert health_data["status"] == "ok"
        assert health_data["database"] == "connected"
        assert health_data["app_name"] == "Neural Network Tuner"

        summary_res = client.get("/api/dashboard/summary")
        assert summary_res.status_code == 200
        summary_data = summary_res.json()
        assert summary_data == {
            "total_models": 0,
            "total_experiments": 0,
            "successful_experiments": 0,
            "avg_size_reduction_pct": 0.0,
            "recent_experiments": [],
        }
