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
from app.services.model_loader import SimpleCNN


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


def test_experiment_comparison_and_history_lifecycle(client: TestClient, tmp_path: Path) -> None:
    model = SimpleCNN(num_classes=10)
    sd_file = tmp_path / "cnn.pth"
    torch.save(model.state_dict(), sd_file)

    with sd_file.open("rb") as f:
        up_res = client.post(
            "/api/models/upload",
            data={"name": "CNN Compare", "architecture": "simple_cnn"},
            files={"file": ("cnn.pth", f, "application/octet-stream")},
        )
    assert up_res.status_code == 201
    model_id = up_res.json()["id"]

    run_res = client.post(
        "/api/optimization/run",
        json={
            "model_id": model_id,
            "technique": "structured_pruning",
            "amount": 0.5,
            "physically_compact": True,
        },
    )
    assert run_res.status_code == 202
    exp_id = run_res.json()["id"]

    # List experiments
    list_res = client.get("/api/experiments", params={"model_id": model_id, "status": "completed"})
    assert list_res.status_code == 200
    assert len(list_res.json()) == 1

    # Compare endpoint
    cmp_res = client.get(f"/api/experiments/{exp_id}/compare")
    assert cmp_res.status_code == 200
    cmp_data = cmp_res.json()
    metric_names = {m["metric"] for m in cmp_data["metrics"]}
    assert "Model Size (MB)" in metric_names
    assert "Avg Latency (ms)" in metric_names
    assert "Total Parameters" in metric_names

    # Delete experiment
    del_res = client.delete(f"/api/experiments/{exp_id}")
    assert del_res.status_code == 200
    assert client.get(f"/api/experiments/{exp_id}/compare").status_code == 404
