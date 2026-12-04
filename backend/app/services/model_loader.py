from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from torchvision import models as tv_models


class ModelLoadError(ValueError):
    """Raised when a model file cannot be safely loaded or matched."""


class SimpleMLP(nn.Module):
    """Lightweight MLP for MNIST-style (1, 1, 28, 28) or (1, 784) inputs."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 256)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)


class SimpleCNN(nn.Module):
    """Lightweight CNN for 3-channel 32x32 images (e.g. CIFAR-10)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


@dataclass(frozen=True)
class ArchitectureSpec:
    key: str
    label: str
    builder: Callable[[], nn.Module]
    input_shape: tuple[int, ...]


SUPPORTED_ARCHITECTURES: dict[str, ArchitectureSpec] = {
    "resnet18": ArchitectureSpec(
        key="resnet18",
        label="ResNet-18 (ImageNet 224x224)",
        builder=lambda: tv_models.resnet18(weights=None),
        input_shape=(1, 3, 224, 224),
    ),
    "resnet34": ArchitectureSpec(
        key="resnet34",
        label="ResNet-34 (ImageNet 224x224)",
        builder=lambda: tv_models.resnet34(weights=None),
        input_shape=(1, 3, 224, 224),
    ),
    "resnet50": ArchitectureSpec(
        key="resnet50",
        label="ResNet-50 (ImageNet 224x224)",
        builder=lambda: tv_models.resnet50(weights=None),
        input_shape=(1, 3, 224, 224),
    ),
    "mobilenet_v2": ArchitectureSpec(
        key="mobilenet_v2",
        label="MobileNetV2 (ImageNet 224x224)",
        builder=lambda: tv_models.mobilenet_v2(weights=None),
        input_shape=(1, 3, 224, 224),
    ),
    "efficientnet_b0": ArchitectureSpec(
        key="efficientnet_b0",
        label="EfficientNet-B0 (ImageNet 224x224)",
        builder=lambda: tv_models.efficientnet_b0(weights=None),
        input_shape=(1, 3, 224, 224),
    ),
    "vgg16": ArchitectureSpec(
        key="vgg16",
        label="VGG-16 (ImageNet 224x224)",
        builder=lambda: tv_models.vgg16(weights=None),
        input_shape=(1, 3, 224, 224),
    ),
    "shufflenet_v2_x0_5": ArchitectureSpec(
        key="shufflenet_v2_x0_5",
        label="ShuffleNetV2 x0.5 (ImageNet 224x224)",
        builder=lambda: tv_models.shufflenet_v2_x0_5(weights=None),
        input_shape=(1, 3, 224, 224),
    ),
    "shufflenet_v2_x1_0": ArchitectureSpec(
        key="shufflenet_v2_x1_0",
        label="ShuffleNetV2 x1.0 (ImageNet 224x224)",
        builder=lambda: tv_models.shufflenet_v2_x1_0(weights=None),
        input_shape=(1, 3, 224, 224),
    ),
    "simple_cnn": ArchitectureSpec(
        key="simple_cnn",
        label="SimpleCNN (3x32x32, 10 classes)",
        builder=lambda: SimpleCNN(num_classes=10),
        input_shape=(1, 3, 32, 32),
    ),
    "simple_mlp": ArchitectureSpec(
        key="simple_mlp",
        label="SimpleMLP (1x28x28, 10 classes)",
        builder=lambda: SimpleMLP(num_classes=10),
        input_shape=(1, 1, 28, 28),
    ),
}


@dataclass
class LoadedModelResult:
    module: nn.Module | None
    state_dict: dict[str, torch.Tensor] | None
    load_mode: str  # "torchscript" | "architecture_state_dict" | "state_dict_only"
    architecture: str
    input_shape: tuple[int, ...] | None
    notes: str | None = None


def list_supported_architectures() -> list[dict[str, Any]]:
    """Return metadata for all supported architectures."""
    return [
        {
            "key": spec.key,
            "label": spec.label,
            "input_shape": list(spec.input_shape),
        }
        for spec in SUPPORTED_ARCHITECTURES.values()
    ]


def _extract_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    """Normalize raw or wrapped state dictionaries and strip DataParallel 'module.' prefix."""
    if isinstance(payload, dict):
        for candidate_key in ("state_dict", "model_state_dict"):
            if candidate_key in payload and isinstance(payload[candidate_key], dict):
                payload = payload[candidate_key]
                break
        if payload and all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in payload.items()):
            if all(k.startswith("module.") for k in payload.keys()):
                return {k[len("module.") :]: v for k, v in payload.items()}
            return payload
    raise ModelLoadError(
        "File does not contain a valid PyTorch state_dict of tensors."
    )


def load_pytorch_model(file_path: Path, architecture: str | None = None) -> LoadedModelResult:
    """
    Safely load a PyTorch model from disk without executing untrusted pickle code.

    - If `architecture` is provided, instantiate the registered architecture and load
      the state_dict with `weights_only=True`.
    - Otherwise, try `torch.jit.load` for TorchScript archives.
    - If that fails, try `torch.load(..., weights_only=True)` to inspect a raw state_dict.
    """
    if not file_path.exists():
        raise ModelLoadError("Model file does not exist on disk.")

    if architecture:
        spec = SUPPORTED_ARCHITECTURES.get(architecture)
        if spec is None:
            raise ModelLoadError(f"Unsupported architecture '{architecture}'.")
        try:
            payload = torch.load(file_path, map_location="cpu", weights_only=True)
            state_dict = _extract_state_dict(payload)
            model = spec.builder()
            model.load_state_dict(state_dict, strict=True)
            model.eval()
            return LoadedModelResult(
                module=model,
                state_dict=None,
                load_mode="architecture_state_dict",
                architecture=spec.key,
                input_shape=spec.input_shape,
            )
        except ModelLoadError:
            raise
        except Exception as exc:
            # If the file is actually a TorchScript archive, load it via jit.load and
            # attach the selected architecture's expected input_shape.
            try:
                scripted = torch.jit.load(str(file_path), map_location="cpu")
                scripted.eval()
                return LoadedModelResult(
                    module=scripted,
                    state_dict=None,
                    load_mode="torchscript",
                    architecture=spec.key,
                    input_shape=spec.input_shape,
                )
            except Exception:
                pass
            sample_keys = ", ".join(list(state_dict.keys())[:4]) if "state_dict" in locals() else ""
            hint = f" (uploaded keys start with: {sample_keys})" if sample_keys else ""
            raise ModelLoadError(
                f"The uploaded state_dict does not match '{spec.key}'{hint}. "
                "Select the architecture that matches your checkpoint, or export the model as "
                "TorchScript (torch.jit.script / torch.jit.trace)."
            ) from exc

    # Try TorchScript first (safe archive format without arbitrary Python unpickling)
    try:
        scripted = torch.jit.load(str(file_path), map_location="cpu")
        scripted.eval()
        return LoadedModelResult(
            module=scripted,
            state_dict=None,
            load_mode="torchscript",
            architecture="torchscript",
            input_shape=None,
        )
    except Exception:
        pass

    # Fallback: safe weights_only=True load for raw state_dicts
    try:
        payload = torch.load(file_path, map_location="cpu", weights_only=True)
        state_dict = _extract_state_dict(payload)
        return LoadedModelResult(
            module=None,
            state_dict=state_dict,
            load_mode="state_dict_only",
            architecture="state_dict (unspecified)",
            input_shape=None,
            notes=(
                "Loaded safely as a raw state_dict. Select a matching architecture "
                "to enable full module graph analysis, profiling, and optimization."
            ),
        )
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError(
            "Unable to safely load this file. For security, arbitrary pickled PyTorch "
            "objects are blocked; upload a TorchScript (.pt/.pth) model or a weights_only "
            f"state_dict paired with a supported architecture. Details: {exc}"
        ) from exc
