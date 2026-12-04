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


def test_profile_simple_cnn_and_persist(client: TestClient, tmp_path: Path) -> None:
    model = SimpleCNN(num_classes=10)
    sd_file = tmp_path / "simple_cnn.pth"
    torch.save(model.state_dict(), sd_file)

    with sd_file.open("rb") as f:
        upload_res = client.post(
            "/api/models/upload",
            data={"name": "CIFAR CNN", "architecture": "simple_cnn"},
            files={"file": ("simple_cnn.pth", f, "application/octet-stream")},
        )
    assert upload_res.status_code == 201
    model_id = upload_res.json()["id"]

    # Profile with 2 warmup + 10 timed runs
    prof_res = client.post(
        f"/api/benchmarking/{model_id}",
        json={"warmup_runs": 2, "benchmark_runs": 10, "device": "cpu"},
    )
    assert prof_res.status_code == 200
    data = prof_res.json()
    assert data["device"] == "cpu"
    assert data["input_shape"] == [1, 3, 32, 32]
    assert data["avg_latency_ms"] > 0
    assert data["median_latency_ms"] > 0
    assert data["throughput_fps"] > 0
    assert data["estimated_macs"] > 0
    assert data["estimated_flops"] == data["estimated_macs"] * 2
    assert len(data["run_latencies_ms"]) == 10

    # Verify persistence via GET
    get_res = client.get(f"/api/benchmarking/{model_id}")
    assert get_res.status_code == 200
    assert get_res.json()["avg_latency_ms"] == data["avg_latency_ms"]


def test_profile_rejects_raw_state_dict_and_bad_shape(client: TestClient, tmp_path: Path) -> None:
    model = SimpleCNN(num_classes=10)
    sd_file = tmp_path / "raw_cnn.pth"
    torch.save(model.state_dict(), sd_file)

    with sd_file.open("rb") as f:
        upload_res = client.post(
            "/api/models/upload",
            files={"file": ("raw_cnn.pth", f, "application/octet-stream")},
        )
    assert upload_res.status_code == 201
    raw_id = upload_res.json()["id"]

    res_raw = client.post(f"/api/benchmarking/{raw_id}", json={})
    assert res_raw.status_code == 400
    assert "raw state_dict" in res_raw.json()["detail"].lower()

    # Re-analyze with simple_cnn, then send wrong input shape
    client.post(f"/api/analysis/{raw_id}", json={"architecture": "simple_cnn"})
    res_bad_shape = client.post(
        f"/api/benchmarking/{raw_id}",
        json={"input_shape": [1, 1, 28, 28]},
    )
    assert res_bad_shape.status_code == 400
    assert "forward pass failed" in res_bad_shape.json()["detail"].lower()
