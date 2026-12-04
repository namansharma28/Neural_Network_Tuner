from pathlib import Path
import sys

import torch

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.model_loader import SimpleCNN, SimpleMLP
from app.services.pruning import apply_structured_pruning, apply_unstructured_pruning


def test_unstructured_pruning_increases_sparsity(tmp_path: Path) -> None:
    model = SimpleMLP(num_classes=10)
    save_path = tmp_path / "unstructured.pth"
    result = apply_unstructured_pruning(
        model,
        amount=0.4,
        method="l1_global",
        save_path=save_path,
    )
    assert save_path.exists()
    assert result["sparsity_pct"] >= 35.0
    assert result["remaining_nonzero_params"] < result["original_nonzero_params"]
    assert result["physically_compacted"] is False

    # Forward pass still works
    out = result["model"](torch.randn(1, 1, 28, 28))
    assert out.shape == (1, 10)


def test_structured_pruning_compacts_simple_cnn(tmp_path: Path) -> None:
    model = SimpleCNN(num_classes=10)
    save_path = tmp_path / "structured.pt"
    result = apply_structured_pruning(
        model,
        amount=0.5,
        norm_order=1,
        physically_compact=True,
        save_path=save_path,
    )
    assert save_path.exists()
    assert result["physically_compacted"] is True
    assert result["remaining_total_params"] < result["original_total_params"]
    assert result["param_reduction_pct"] > 0.0

    # Forward pass with standard CIFAR input shape still works on compacted model
    out = result["model"](torch.randn(1, 3, 32, 32))
    assert out.shape == (1, 10)
