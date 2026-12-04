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
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(settings, "DATABASE_PATH", test_db)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "OPTIMIZED_DIR", tmp_path / "optimized_models")
    monkeypatch.setattr(settings, "REPORTS_DIR", tmp_path / "reports")

    init_db(test_db)
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_supported_architectures_endpoint(client: TestClient) -> None:
    res = client.get("/api/models/architectures")
    assert res.status_code == 200
    keys = {item["key"] for item in res.json()}
    assert {"resnet18", "mobilenet_v2", "simple_cnn", "simple_mlp"}.issubset(keys)


def test_upload_rejects_invalid_extension_and_empty_file(client: TestClient) -> None:
    bad_ext = client.post(
        "/api/models/upload",
        files={"file": ("model.txt", b"not a model", "text/plain")},
    )
    assert bad_ext.status_code == 400
    assert "Unsupported file extension" in bad_ext.json()["detail"]

    empty_file = client.post(
        "/api/models/upload",
        files={"file": ("empty.pt", b"", "application/octet-stream")},
    )
    assert empty_file.status_code == 400
    assert "empty" in empty_file.json()["detail"].lower()


def test_upload_torchscript_and_delete(client: TestClient, tmp_path: Path) -> None:
    model = SimpleMLP(num_classes=10)
    expected_params = sum(p.numel() for p in model.parameters())
    scripted = torch.jit.script(model)
    model_file = tmp_path / "simple_mlp_ts.pt"
    scripted.save(str(model_file))

    with model_file.open("rb") as f:
        upload_res = client.post(
            "/api/models/upload",
            data={"name": "MNIST MLP"},
            files={"file": ("simple_mlp_ts.pt", f, "application/octet-stream")},
        )

    assert upload_res.status_code == 201
    data = upload_res.json()
    assert data["name"] == "MNIST MLP"
    assert data["architecture"] == "torchscript"
    assert data["total_params"] == expected_params
    assert data["analysis"]["load_mode"] == "torchscript"
    assert data["analysis"]["num_layers"] >= 3
    assert "file_path" not in data

    model_id = data["id"]

    # List models
    list_res = client.get("/api/models")
    assert list_res.status_code == 200
    assert len(list_res.json()) == 1

    # Fetch analysis endpoint
    analysis_res = client.get(f"/api/analysis/{model_id}")
    assert analysis_res.status_code == 200
    assert analysis_res.json()["total_parameters"] == expected_params

    # Delete model
    del_res = client.delete(f"/api/models/{model_id}")
    assert del_res.status_code == 200
    assert client.get(f"/api/models/{model_id}").status_code == 404


def test_upload_state_dict_and_reanalyze_with_architecture(client: TestClient, tmp_path: Path) -> None:
    model = SimpleMLP(num_classes=10)
    expected_params = sum(p.numel() for p in model.parameters())
    sd_file = tmp_path / "simple_mlp_sd.pth"
    torch.save(model.state_dict(), sd_file)

    # First upload without architecture hint -> safe state_dict_only mode
    with sd_file.open("rb") as f:
        upload_res = client.post(
            "/api/models/upload",
            files={"file": ("simple_mlp_sd.pth", f, "application/octet-stream")},
        )

    assert upload_res.status_code == 201
    data = upload_res.json()
    assert data["analysis"]["load_mode"] == "state_dict_only"
    assert data["total_params"] == expected_params

    # Re-analyze with matching architecture
    re_res = client.post(
        f"/api/analysis/{data['id']}",
        json={"architecture": "simple_mlp"},
    )
    assert re_res.status_code == 200
    re_data = re_res.json()
    assert re_data["architecture"] == "simple_mlp"
    assert re_data["analysis"]["load_mode"] == "architecture_state_dict"
    assert re_data["analysis"]["supported_input_dimensions"] == [1, 1, 28, 28]
