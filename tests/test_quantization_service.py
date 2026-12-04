from pathlib import Path
import sys

import torch

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.model_loader import SimpleMLP
from app.services.quantization import apply_quantization


def test_dynamic_int8_quantization_reduces_size(tmp_path: Path) -> None:
    model = SimpleMLP(num_classes=10).eval()
    fp32_path = tmp_path / "fp32.pth"
    torch.save(model.state_dict(), fp32_path)

    q_path = tmp_path / "quantized_dynamic.pt"
    result = apply_quantization(model, mode="dynamic_int8", save_path=q_path)
    assert q_path.exists()
    assert result["original_precision"] == "fp32"
    assert result["optimized_precision"] == "int8"
    assert q_path.stat().st_size < fp32_path.stat().st_size

    out = result["model"](torch.randn(1, 1, 28, 28))
    assert out.shape == (1, 10)


def test_static_int8_quantization_simple_mlp(tmp_path: Path) -> None:
    model = SimpleMLP(num_classes=10).eval()
    q_path = tmp_path / "quantized_static.pt"
    result = apply_quantization(
        model,
        mode="static_int8",
        input_shape=(1, 1, 28, 28),
        calibration_batches=2,
        save_path=q_path,
    )
    assert q_path.exists()
    assert result["optimized_precision"] == "int8"

    out = result["model"](torch.randn(1, 1, 28, 28))
    assert out.shape == (1, 10)
