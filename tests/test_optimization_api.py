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


def test_optimization_end_to_end_quantization_and_download(client: TestClient, tmp_path: Path) -> None:
    model = SimpleMLP(num_classes=10)
    sd_file = tmp_path / "mlp.pth"
    torch.save(model.state_dict(), sd_file)

    with sd_file.open("rb") as f:
        up_res = client.post(
            "/api/models/upload",
            data={"name": "MLP Opt Test", "architecture": "simple_mlp"},
            files={"file": ("mlp.pth", f, "application/octet-stream")},
        )
    assert up_res.status_code == 201
    model_id = up_res.json()["id"]

    run_res = client.post(
        "/api/optimization/run",
        json={
            "model_id": model_id,
            "technique": "quantization",
            "quantization_mode": "dynamic_int8",
        },
    )
    assert run_res.status_code == 202
    exp_id = run_res.json()["id"]

    # TestClient runs BackgroundTasks synchronously before returning
    detail_res = client.get(f"/api/optimization/experiments/{exp_id}")
    assert detail_res.status_code == 200
    exp = detail_res.json()
    assert exp["status"] == "completed"
    assert exp["progress_pct"] == 100
    assert exp["has_artifact"] is True
    assert exp["optimized_size_bytes"] < exp["original_size_bytes"]
    assert exp["size_reduction_pct"] > 0.0
    assert exp["result"]["optimized_precision"] == "int8"

    # Verify download endpoint
    dl_res = client.get(f"/api/optimization/download/{exp_id}")
    assert dl_res.status_code == 200
    assert len(dl_res.content) == exp["optimized_size_bytes"]
