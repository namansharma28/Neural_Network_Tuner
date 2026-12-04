import copy
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split


class FineTuningError(ValueError):
    """Raised when fine-tuning configuration or dataset loading fails."""


def _build_demo_dataset(
    input_shape: tuple[int, ...],
    num_classes: int,
    num_samples: int = 120,
) -> TensorDataset:
    """
    Generate a small, clearly labeled synthetic demonstration dataset with learnable
    class-conditional patterns for testing the fine-tuning pipeline offline.
    """
    generator = torch.Generator().manual_seed(42)
    feature_shape = input_shape[1:]
    labels = torch.arange(num_samples) % num_classes
    class_offsets = torch.linspace(-1.0, 1.0, steps=num_classes)
    inputs = torch.randn((num_samples, *feature_shape), generator=generator) * 0.5
    for idx in range(num_samples):
        inputs[idx] = inputs[idx] + class_offsets[labels[idx]]
    return TensorDataset(inputs, labels.long())


def _load_user_dataset(dataset_path: Path) -> TensorDataset:
    """Load a user-supplied .npz or .pt dataset containing (X, y) tensors/arrays."""
    if not dataset_path.exists():
        raise FineTuningError("Dataset file not found.")

    suffix = dataset_path.suffix.lower()
    if suffix == ".npz":
        data = np.load(dataset_path)
        if "X" not in data or "y" not in data:
            raise FineTuningError("NPZ dataset must contain 'X' and 'y' arrays.")
        x_tensor = torch.from_numpy(data["X"]).float()
        y_tensor = torch.from_numpy(data["y"]).long()
        return TensorDataset(x_tensor, y_tensor)

    if suffix in {".pt", ".pth"}:
        payload = torch.load(dataset_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or "X" not in payload or "y" not in payload:
            raise FineTuningError("PyTorch dataset must be a dict with 'X' and 'y' tensors.")
        return TensorDataset(payload["X"].float(), payload["y"].long())

    raise FineTuningError(f"Unsupported dataset extension '{suffix}'. Use .npz or .pt/.pth.")


def fine_tune_model(
    module: nn.Module,
    *,
    input_shape: tuple[int, ...] | list[int],
    dataset_source: str = "synthetic_demo",
    dataset_path: Path | None = None,
    epochs: int = 3,
    learning_rate: float = 1e-3,
    batch_size: int = 16,
    optimizer_name: str = "adam",
    val_split: float = 0.2,
    save_path: Path | None = None,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """
    Fine-tune a PyTorch nn.Module on a user-supplied dataset or the clearly labeled
    synthetic demonstration dataset, tracking train/val loss and accuracy per epoch.
    """
    if isinstance(module, torch.jit.ScriptModule):
        raise FineTuningError(
            "TorchScript archives cannot be fine-tuned directly. "
            "Upload a state_dict paired with a supported architecture."
        )
    if epochs < 1 or epochs > 50:
        raise FineTuningError("epochs must be between 1 and 50.")
    if learning_rate <= 0 or learning_rate > 1.0:
        raise FineTuningError("learning_rate must be in (0, 1.0].")
    if batch_size < 1 or batch_size > 512:
        raise FineTuningError("batch_size must be between 1 and 512.")
    if not (0.05 <= val_split <= 0.5):
        raise FineTuningError("val_split must be between 0.05 and 0.5.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tuned_model = copy.deepcopy(module).to(device)

    # Infer output classes with a dummy forward pass
    try:
        with torch.no_grad():
            dummy_out = tuned_model(torch.randn(1, *input_shape[1:], device=device))
        if dummy_out.ndim != 2:
            raise FineTuningError("Fine-tuning expects classification logits of shape (N, num_classes).")
        num_classes = int(dummy_out.shape[1])
    except FineTuningError:
        raise
    except Exception as exc:
        raise FineTuningError(f"Model forward pass failed for shape {list(input_shape)}: {exc}") from exc

    if dataset_source == "synthetic_demo":
        dataset = _build_demo_dataset(tuple(input_shape), num_classes=num_classes)
        dataset_label = "Synthetic Demonstration Dataset (labeled offline test data)"
    elif dataset_source == "uploaded" and dataset_path is not None:
        dataset = _load_user_dataset(dataset_path)
        dataset_label = dataset_path.name
    else:
        raise FineTuningError(
            "Invalid dataset_source. Use 'synthetic_demo' or provide an uploaded .npz/.pt dataset."
        )

    total_len = len(dataset)
    val_len = max(1, int(total_len * val_split))
    train_len = total_len - val_len
    if train_len < 1:
        raise FineTuningError("Dataset too small for train/validation split.")

    train_ds, val_ds = random_split(
        dataset,
        [train_len, val_len],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    trainable_params = [p for p in tuned_model.parameters() if p.requires_grad]
    if not trainable_params:
        raise FineTuningError("Model has no trainable parameters.")

    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(trainable_params, lr=learning_rate)
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(trainable_params, lr=learning_rate, momentum=0.9)
    else:
        raise FineTuningError(f"Unsupported optimizer '{optimizer_name}'. Use 'adam' or 'sgd'.")

    criterion = nn.CrossEntropyLoss()
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        tuned_model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            logits = tuned_model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item()) * len(y_batch)
            train_correct += int((logits.argmax(dim=1) == y_batch).sum().item())
            train_count += len(y_batch)

        tuned_model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_count = 0

        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                logits = tuned_model(x_batch)
                loss = criterion(logits, y_batch)
                val_loss_sum += float(loss.item()) * len(y_batch)
                val_correct += int((logits.argmax(dim=1) == y_batch).sum().item())
                val_count += len(y_batch)

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": round(train_loss_sum / train_count, 4),
            "val_loss": round(val_loss_sum / val_count, 4),
            "train_acc": round((train_correct / train_count) * 100.0, 2),
            "val_acc": round((val_correct / val_count) * 100.0, 2),
        }
        history.append(epoch_metrics)
        if progress_callback is not None:
            progress_callback(epoch, epochs, epoch_metrics)

    tuned_model = tuned_model.cpu().eval()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tuned_model.state_dict(), save_path)

    final = history[-1]
    return {
        "model": tuned_model,
        "technique": "fine_tuning",
        "device": device.type,
        "dataset_label": dataset_label,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "optimizer": optimizer_name,
        "final_train_loss": final["train_loss"],
        "final_val_loss": final["val_loss"],
        "final_train_acc": final["train_acc"],
        "final_val_acc": final["val_acc"],
        "history": history,
    }
