from collections import defaultdict
from typing import Any

import torch.nn as nn

from app.services.model_loader import LoadedModelResult


def _bytes_to_mb(size_bytes: int) -> float:
    return round(size_bytes / (1024 * 1024), 4)


def _analyze_module(module: nn.Module) -> dict[str, Any]:
    """Inspect an nn.Module for parameter counts, layer breakdown, and memory size."""
    total_params = 0
    trainable_params = 0
    param_memory_bytes = 0

    for param in module.parameters():
        count = param.numel()
        total_params += count
        if param.requires_grad:
            trainable_params += count
        param_memory_bytes += count * param.element_size()

    for buf in module.buffers():
        param_memory_bytes += buf.numel() * buf.element_size()

    layers: list[dict[str, Any]] = []
    distribution_map: dict[str, int] = defaultdict(int)

    for name, sub in module.named_modules():
        if name == "":
            continue
        # Leaf modules (or modules with direct parameters)
        has_children = any(True for _ in sub.children())
        direct_params = list(sub.named_parameters(recurse=False))
        if has_children and not direct_params:
            continue

        layer_type = sub.__class__.__name__
        layer_total = sum(p.numel() for _, p in direct_params)
        layer_trainable = sum(p.numel() for _, p in direct_params if p.requires_grad)
        weight_shapes = {p_name: list(p.shape) for p_name, p in direct_params}

        layers.append(
            {
                "name": name,
                "layer_type": layer_type,
                "num_params": layer_total,
                "trainable_params": layer_trainable,
                "weight_shapes": weight_shapes,
            }
        )
        if layer_total > 0:
            distribution_map[layer_type] += layer_total

    distribution = [
        {
            "layer_type": layer_type,
            "params": count,
            "percentage": round((count / total_params) * 100, 2) if total_params > 0 else 0.0,
        }
        for layer_type, count in sorted(distribution_map.items(), key=lambda item: item[1], reverse=True)
    ]

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "non_trainable_parameters": total_params - trainable_params,
        "num_layers": len(layers),
        "layers": layers,
        "parameter_distribution": distribution,
        "param_memory_bytes": param_memory_bytes,
    }


def _analyze_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Inspect a raw state_dict when no nn.Module architecture is attached."""
    total_params = 0
    param_memory_bytes = 0
    layers: list[dict[str, Any]] = []
    distribution_map: dict[str, int] = defaultdict(int)

    for key, tensor in state_dict.items():
        count = int(tensor.numel())
        total_params += count
        param_memory_bytes += count * int(tensor.element_size())
        dtype_name = str(tensor.dtype).replace("torch.", "")
        distribution_map[dtype_name] += count
        layers.append(
            {
                "name": key,
                "layer_type": f"Tensor ({dtype_name})",
                "num_params": count,
                "trainable_params": count,
                "weight_shapes": {"tensor": list(tensor.shape)},
            }
        )

    distribution = [
        {
            "layer_type": layer_type,
            "params": count,
            "percentage": round((count / total_params) * 100, 2) if total_params > 0 else 0.0,
        }
        for layer_type, count in sorted(distribution_map.items(), key=lambda item: item[1], reverse=True)
    ]

    return {
        "total_parameters": total_params,
        "trainable_parameters": total_params,
        "non_trainable_parameters": 0,
        "num_layers": len(layers),
        "layers": layers,
        "parameter_distribution": distribution,
        "param_memory_bytes": param_memory_bytes,
    }


def analyze_loaded_model(
    loaded: LoadedModelResult,
    model_name: str,
    file_size_bytes: int,
) -> dict[str, Any]:
    """Produce a structured architecture analysis report for a safely loaded model."""
    if loaded.module is not None:
        details = _analyze_module(loaded.module)
    elif loaded.state_dict is not None:
        details = _analyze_state_dict(loaded.state_dict)
    else:
        raise ValueError("LoadedModelResult contains neither a module nor a state_dict.")

    return {
        "model_name": model_name,
        "architecture": loaded.architecture,
        "load_mode": loaded.load_mode,
        "total_parameters": details["total_parameters"],
        "trainable_parameters": details["trainable_parameters"],
        "non_trainable_parameters": details["non_trainable_parameters"],
        "num_layers": details["num_layers"],
        "layers": details["layers"],
        "parameter_distribution": details["parameter_distribution"],
        "disk_size_bytes": file_size_bytes,
        "disk_size_mb": _bytes_to_mb(file_size_bytes),
        "param_memory_bytes": details["param_memory_bytes"],
        "param_memory_mb": _bytes_to_mb(details["param_memory_bytes"]),
        "supported_input_dimensions": list(loaded.input_shape) if loaded.input_shape else None,
        "notes": loaded.notes,
    }
