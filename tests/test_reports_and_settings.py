from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest
import torch

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.database.connection import init_db
from app.main import create_app
from app.services.model_loader import SimpleMLP


@pytest.fixture()
def client(tmp_path: Path, monkeypatch):
    test_db = tmp_path / "test_nntuner.db"
    monkeypatch.setattr(settings, "DATABASE_PATH", test_db)
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "OPTIMIZED_DIR", tmp_path / "optimized_models")
    monkeypatch.setattr(settings, "REPORTS_DIR", tmp_path / "reports")

    init_db(test_db)
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_reports_pdf_csv_and_settings(client: TestClient, tmp_path: Path) -> None:
    # Settings endpoint
    settings_res = client.get("/api/settings")
    assert settings_res.status_code == 200
    assert settings_res.json()["app_name"] == "Neural Network Tuner"
    assert "torch_version" in settings_res.json()

    # Upload + optimize to generate an experiment
    model = SimpleMLP(num_classes=10)
    sd_file = tmp_path / "mlp.pth"
    torch.save(model.state_dict(), sd_file)
    with sd_file.open("rb") as f:
        up_res = client.post(
            "/api/models/upload",
            data={"name": "MLP Report", "architecture": "simple_mlp"},
            files={"file": ("mlp.pth", f, "application/octet-stream")},
        )
    model_id = up_res.json()["id"]

    run_res = client.post(
        "/api/optimization/run",
        json={"model_id": model_id, "technique": "unstructured_pruning", "amount": 0.3},
    )
    exp_id = run_res.json()["id"]

    # CSV report
    csv_res = client.get(f"/api/reports/{exp_id}/csv")
    assert csv_res.status_code == 200
    assert "Neural Network Tuner - Optimization Report" in csv_res.text

    # All experiments summary CSV
    all_csv_res = client.get("/api/reports/summary/csv")
    assert all_csv_res.status_code == 200
    assert "MLP Report" in all_csv_res.text

    # PDF report
    pdf_res = client.get(f"/api/reports/{exp_id}/pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.content.startswith(b"%PDF-1.4")
    assert b"%%EOF" in pdf_res.content
