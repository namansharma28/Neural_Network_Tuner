from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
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
    monkeypatch.setattr(settings, "DATASETS_DIR", tmp_path / "datasets")

    init_db(test_db)
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_dataset_upload_and_chained_pipeline(client: TestClient, tmp_path: Path) -> None:
    # 1. Upload user .npz dataset
    ds_path = tmp_path / "mnist_sample.npz"
    x = np.random.randn(40, 1, 28, 28).astype(np.float32)
    y = np.random.randint(0, 10, size=(40,), dtype=np.int64)
    np.savez(ds_path, X=x, y=y)

    with ds_path.open("rb") as f:
        ds_res = client.post(
            "/api/datasets/upload",
            files={"file": ("mnist_sample.npz", f, "application/octet-stream")},
        )
    assert ds_res.status_code == 201
    ds_filename = ds_res.json()["filename"]
    assert ds_res.json()["num_samples"] == 40
    assert len(client.get("/api/datasets").json()) == 1

    # 2. Upload SimpleMLP model
    model = SimpleMLP(num_classes=10)
    sd_file = tmp_path / "mlp.pth"
    torch.save(model.state_dict(), sd_file)
    with sd_file.open("rb") as f:
        up_res = client.post(
            "/api/models/upload",
            data={"name": "MLP Chained", "architecture": "simple_mlp"},
            files={"file": ("mlp.pth", f, "application/octet-stream")},
        )
    model_id = up_res.json()["id"]

    # 3. Run chained_pipeline: structured pruning -> fine-tuning (uploaded dataset) -> dynamic INT8
    pipe_res = client.post(
        "/api/optimization/run",
        json={
            "model_id": model_id,
            "technique": "chained_pipeline",
            "pipeline_pruning_type": "structured_pruning",
            "pipeline_fine_tune": True,
            "pipeline_quantize": True,
            "amount": 0.25,
            "dataset_source": "uploaded",
            "dataset_filename": ds_filename,
            "epochs": 2,
        },
    )
    assert pipe_res.status_code == 202
    exp = client.get(f"/api/optimization/experiments/{pipe_res.json()['id']}").json()
    assert exp["status"] == "completed"
    assert exp["result"]["optimized_precision"] == "int8"
    assert len(exp["result"]["history"]) == 2
    assert len(exp["result"]["stages"]) == 3

    # 4. Also test step-by-step chaining via source_experiment_id
    prune_res = client.post(
        "/api/optimization/run",
        json={"model_id": model_id, "technique": "unstructured_pruning", "amount": 0.3},
    )
    assert prune_res.status_code == 202
    prune_id = prune_res.json()["id"]

    ft_res = client.post(
        "/api/optimization/run",
        json={
            "model_id": model_id,
            "source_experiment_id": prune_id,
            "technique": "fine_tuning",
            "dataset_source": "uploaded",
            "dataset_filename": ds_filename,
            "epochs": 1,
        },
    )
    assert ft_res.status_code == 202
    ft_exp = client.get(f"/api/optimization/experiments/{ft_res.json()['id']}").json()
    assert ft_exp["status"] == "completed"
