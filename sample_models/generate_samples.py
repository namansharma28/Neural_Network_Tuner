"""Generate ready-to-upload sample PyTorch models in sample_models/."""

from pathlib import Path
import sys

import torch
from torchvision import models as tv_models

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.model_loader import SimpleCNN, SimpleMLP


def main() -> None:
    out_dir = Path(__file__).resolve().parent

    # 1. TorchScript SimpleMLP (auto-detected without selecting architecture)
    mlp = SimpleMLP(num_classes=10).eval()
    torch.jit.script(mlp).save(str(out_dir / "simple_mlp_torchscript.pt"))

    # 2. TorchScript SimpleCNN (auto-detected without selecting architecture)
    cnn = SimpleCNN(num_classes=10).eval()
    torch.jit.script(cnn).save(str(out_dir / "simple_cnn_torchscript.pt"))

    # 3. state_dict for ResNet-18 (pair with 'resnet18' architecture on upload)
    resnet18 = tv_models.resnet18(weights=None).eval()
    torch.save(resnet18.state_dict(), out_dir / "resnet18_state_dict.pth")

    print(f"Generated sample models in {out_dir}")


if __name__ == "__main__":
    main()
