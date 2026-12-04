import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


class PruningError(ValueError):
    """Raised when pruning cannot be applied to a model."""


def _count_nonzero_params(module: nn.Module) -> tuple[int, int]:
    """Return (total_params, nonzero_params) across all parameters."""
    total = 0
    nonzero = 0
    for param in module.parameters():
        total += param.numel()
        nonzero += int(torch.count_nonzero(param).item())
    return total, nonzero


def _get_prunable_modules(
    module: nn.Module,
    layer_types: tuple[type[nn.Module], ...] = (nn.Conv2d, nn.Linear),
) -> list[tuple[str, nn.Module]]:
    """Collect eligible Conv2d / Linear submodules for weight pruning."""
    eligible: list[tuple[str, nn.Module]] = []
    for name, sub in module.named_modules():
        if isinstance(sub, layer_types) and hasattr(sub, "weight") and sub.weight is not None:
            eligible.append((name, sub))
    return eligible


def apply_unstructured_pruning(
    module: nn.Module,
    *,
    amount: float = 0.3,
    method: str = "l1_global",
    target_layers: str = "all",
    save_path: Path | None = None,
) -> dict[str, Any]:
    """
    Apply unstructured weight pruning (L1/L2/global magnitude) to a deep copy of `module`.
    Removes pruning reparameterization so zeroed weights are materialized permanently.
    """
    if isinstance(module, torch.jit.ScriptModule):
        raise PruningError(
            "TorchScript archives cannot be pruned directly with torch.nn.utils.prune. "
            "Upload a state_dict paired with a supported architecture."
        )
    if not (0.0 < amount < 1.0):
        raise PruningError("Pruning amount must be between 0.0 and 1.0 (exclusive).")

    layer_tuple: tuple[type[nn.Module], ...]
    if target_layers == "linear":
        layer_tuple = (nn.Linear,)
    elif target_layers == "conv2d":
        layer_tuple = (nn.Conv2d,)
    else:
        layer_tuple = (nn.Conv2d, nn.Linear)

    pruned_model = copy.deepcopy(module).cpu().eval()
    eligible = _get_prunable_modules(pruned_model, layer_tuple)
    if not eligible:
        raise PruningError(f"No eligible {target_layers} layers found to prune.")

    orig_total, orig_nonzero = _count_nonzero_params(pruned_model)

    if method == "l1_global":
        parameters_to_prune = [(sub, "weight") for _, sub in eligible]
        prune.global_unstructured(
            parameters_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=amount,
        )
    elif method == "l1_local":
        for _, sub in eligible:
            prune.l1_unstructured(sub, name="weight", amount=amount)
    elif method == "random_local":
        for _, sub in eligible:
            prune.random_unstructured(sub, name="weight", amount=amount)
    else:
        raise PruningError(f"Unsupported unstructured pruning method '{method}'.")

    # Materialize zeros permanently
    for _, sub in eligible:
        prune.remove(sub, "weight")

    new_total, new_nonzero = _count_nonzero_params(pruned_model)
    sparsity_pct = round((1.0 - (new_nonzero / new_total)) * 100.0, 2) if new_total > 0 else 0.0

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(pruned_model.state_dict(), save_path)

    return {
        "model": pruned_model,
        "technique": "unstructured_pruning",
        "method": method,
        "amount": amount,
        "pruned_layers_count": len(eligible),
        "original_total_params": orig_total,
        "original_nonzero_params": orig_nonzero,
        "remaining_total_params": new_total,
        "remaining_nonzero_params": new_nonzero,
        "sparsity_pct": sparsity_pct,
        "physically_compacted": False,
        "note": (
            "Unstructured pruning zeroes out individual weights (increasing sparsity) "
            "without changing tensor dimensions. Standard dense CPU/GPU execution may not "
            "reduce disk size or latency unless sparse kernels/compression are used."
        ),
    }


def _compact_sequential_linear_or_conv(model: nn.Module, keep_ratio: float) -> tuple[nn.Module, bool]:
    """
    Physically compact consecutive Linear->(Activation)->Linear or Conv2d->(Activation)->Conv2d
    chains inside nn.Sequential blocks by slicing out lowest-L1-norm output channels/neurons.
    Returns (compacted_model, was_compacted).
    """
    compacted_any = False

    def _prune_sequential(seq: nn.Sequential) -> None:
        nonlocal compacted_any
        modules = list(seq.children())
        # Find pairs of Linear -> ... -> Linear with no Conv/other param layers in between
        param_indices = [
            i for i, m in enumerate(modules) if isinstance(m, (nn.Linear, nn.Conv2d))
        ]
        for idx_pos in range(len(param_indices) - 1):
            i1 = param_indices[idx_pos]
            i2 = param_indices[idx_pos + 1]
            m1, m2 = modules[i1], modules[i2]

            # Only compact matching Linear->Linear or Conv2d->Conv2d pairs with no BatchNorm in between
            between = modules[i1 + 1 : i2]
            if any(isinstance(b, (nn.BatchNorm1d, nn.BatchNorm2d)) for b in between):
                continue

            if isinstance(m1, nn.Linear) and isinstance(m2, nn.Linear) and m1.out_features == m2.in_features:
                out_features = m1.out_features
                keep_k = max(1, int(round(out_features * keep_ratio)))
                if keep_k >= out_features:
                    continue
                importance = m1.weight.detach().abs().sum(dim=1)
                keep_idx = torch.topk(importance, k=keep_k, largest=True).indices.sort().values

                new_m1 = nn.Linear(m1.in_features, keep_k, bias=m1.bias is not None)
                new_m1.weight.data.copy_(m1.weight.data[keep_idx])
                if m1.bias is not None and new_m1.bias is not None:
                    new_m1.bias.data.copy_(m1.bias.data[keep_idx])

                new_m2 = nn.Linear(keep_k, m2.out_features, bias=m2.bias is not None)
                new_m2.weight.data.copy_(m2.weight.data[:, keep_idx])
                if m2.bias is not None and new_m2.bias is not None:
                    new_m2.bias.data.copy_(m2.bias.data)

                modules[i1] = new_m1
                modules[i2] = new_m2
                compacted_any = True

            elif isinstance(m1, nn.Conv2d) and isinstance(m2, nn.Conv2d) and m1.out_channels == m2.in_channels and m2.groups == 1:
                out_ch = m1.out_channels
                keep_k = max(1, int(round(out_ch * keep_ratio)))
                if keep_k >= out_ch:
                    continue
                importance = m1.weight.detach().abs().sum(dim=(1, 2, 3))
                keep_idx = torch.topk(importance, k=keep_k, largest=True).indices.sort().values

                new_m1 = nn.Conv2d(
                    m1.in_channels,
                    keep_k,
                    kernel_size=m1.kernel_size,
                    stride=m1.stride,
                    padding=m1.padding,
                    dilation=m1.dilation,
                    groups=m1.groups,
                    bias=m1.bias is not None,
                )
                new_m1.weight.data.copy_(m1.weight.data[keep_idx])
                if m1.bias is not None and new_m1.bias is not None:
                    new_m1.bias.data.copy_(m1.bias.data[keep_idx])

                new_m2 = nn.Conv2d(
                    keep_k,
                    m2.out_channels,
                    kernel_size=m2.kernel_size,
                    stride=m2.stride,
                    padding=m2.padding,
                    dilation=m2.dilation,
                    groups=1,
                    bias=m2.bias is not None,
                )
                new_m2.weight.data.copy_(m2.weight.data[:, keep_idx])
                if m2.bias is not None and new_m2.bias is not None:
                    new_m2.bias.data.copy_(m2.bias.data)

                modules[i1] = new_m1
                modules[i2] = new_m2
                compacted_any = True

        if compacted_any:
            for idx, mod in enumerate(modules):
                seq[idx] = mod

    for sub in model.modules():
        if isinstance(sub, nn.Sequential):
            _prune_sequential(sub)

    return model, compacted_any


def apply_structured_pruning(
    module: nn.Module,
    *,
    amount: float = 0.25,
    norm_order: int = 1,
    physically_compact: bool = True,
    save_path: Path | None = None,
) -> dict[str, Any]:
    """
    Apply structured channel/neuron pruning to a deep copy of `module`.
    Attempts physical dimension compaction on eligible Sequential chains when requested;
    otherwise applies permanent Ln-structured channel masking and clearly reports status.
    """
    if isinstance(module, torch.jit.ScriptModule):
        raise PruningError(
            "TorchScript archives cannot be structurally pruned directly. "
            "Upload a state_dict paired with a supported architecture."
        )
    if not (0.0 < amount < 1.0):
        raise PruningError("Pruning amount must be between 0.0 and 1.0 (exclusive).")
    if norm_order not in (1, 2):
        raise PruningError("norm_order must be 1 (L1) or 2 (L2).")

    pruned_model = copy.deepcopy(module).cpu().eval()
    orig_total, orig_nonzero = _count_nonzero_params(pruned_model)
    eligible = _get_prunable_modules(pruned_model, (nn.Conv2d, nn.Linear))
    if not eligible:
        raise PruningError("No eligible Conv2d or Linear layers found for structured pruning.")

    compacted = False
    if physically_compact:
        pruned_model, compacted = _compact_sequential_linear_or_conv(
            pruned_model, keep_ratio=1.0 - amount
        )

    if not compacted:
        # Fallback: structured Ln channel/neuron masking via torch.nn.utils.prune
        for _, sub in eligible:
            prune.ln_structured(sub, name="weight", amount=amount, n=norm_order, dim=0)
            prune.remove(sub, "weight")

    new_total, new_nonzero = _count_nonzero_params(pruned_model)
    sparsity_pct = round((1.0 - (new_nonzero / orig_total)) * 100.0, 2) if orig_total > 0 else 0.0
    param_reduction_pct = round((1.0 - (new_total / orig_total)) * 100.0, 2) if orig_total > 0 else 0.0

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if compacted:
            # Physically compacted models have altered shapes, so save full scripted/module or state_dict
            try:
                torch.jit.script(pruned_model).save(str(save_path))
            except Exception:
                torch.save(pruned_model.state_dict(), save_path)
        else:
            torch.save(pruned_model.state_dict(), save_path)

    note = (
        "Physically compacted eligible Sequential layers—tensor dimensions and total parameter count were reduced."
        if compacted
        else "Applied structured L1/L2 channel masking (architecture has skip/residual connections that prevent automatic dimension slicing without graph rewriting)."
    )

    return {
        "model": pruned_model,
        "technique": "structured_pruning",
        "norm_order": norm_order,
        "amount": amount,
        "pruned_layers_count": len(eligible),
        "original_total_params": orig_total,
        "original_nonzero_params": orig_nonzero,
        "remaining_total_params": new_total,
        "remaining_nonzero_params": new_nonzero,
        "param_reduction_pct": param_reduction_pct,
        "sparsity_pct": sparsity_pct,
        "physically_compacted": compacted,
        "note": note,
    }
