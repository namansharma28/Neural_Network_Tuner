import platform
import statistics
import time
import tracemalloc
from typing import Any

import torch
import torch.nn as nn

from app.services.model_loader import LoadedModelResult


class ProfilingError(ValueError):
    """Raised when a model cannot be profiled (e.g. missing input shape or raw state_dict)."""


def _estimate_macs_and_flops(module: nn.Module, sample_input: torch.Tensor) -> tuple[int | None, int | None]:
    """
    Estimate MACs and FLOPs for standard Conv2d and Linear layers via forward hooks.
    Returns (None, None) for TorchScript modules or architectures without supported layers.
    """
    if isinstance(module, torch.jit.ScriptModule):
        return None, None

    total_macs = 0
    handles: list[Any] = []

    def conv2d_hook(mod: nn.Conv2d, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        # out shape: (N, C_out, H_out, W_out)
        batch = out.shape[0]
        out_elements = out.numel() // max(batch, 1)
        kernel_ops = (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        total_macs += batch * out_elements * kernel_ops

    def linear_hook(mod: nn.Linear, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        batch_elements = out.numel() // max(mod.out_features, 1)
        total_macs += batch_elements * mod.in_features * mod.out_features

    for sub in module.modules():
        if isinstance(sub, nn.Conv2d):
            handles.append(sub.register_forward_hook(conv2d_hook))
        elif isinstance(sub, nn.Linear):
            handles.append(sub.register_forward_hook(linear_hook))

    if not handles:
        return None, None

    try:
        with torch.no_grad():
            module(sample_input)
    finally:
        for h in handles:
            h.remove()

    if total_macs == 0:
        return None, None
    return int(total_macs), int(total_macs * 2)


def profile_loaded_model(
    loaded: LoadedModelResult,
    *,
    file_size_bytes: int,
    input_shape: list[int] | None = None,
    warmup_runs: int = 5,
    benchmark_runs: int = 20,
    device_preference: str = "auto",
) -> dict[str, Any]:
    """
    Benchmark inference latency, throughput, memory usage, and estimated MACs/FLOPs
    under controlled, repeatable conditions.
    """
    if loaded.module is None:
        raise ProfilingError(
            "Cannot profile a raw state_dict without an architecture. "
            "Re-analyze the model with a matching architecture first."
        )

    resolved_shape = input_shape or (list(loaded.input_shape) if loaded.input_shape else None)
    if not resolved_shape or len(resolved_shape) < 2 or any(d <= 0 for d in resolved_shape):
        raise ProfilingError(
            "A valid positive input_shape (e.g., [1, 3, 224, 224]) is required for profiling."
        )

    if warmup_runs < 0 or warmup_runs > 100:
        raise ProfilingError("warmup_runs must be between 0 and 100.")
    if benchmark_runs < 1 or benchmark_runs > 500:
        raise ProfilingError("benchmark_runs must be between 1 and 500.")

    if device_preference == "cuda":
        if not torch.cuda.is_available():
            raise ProfilingError("CUDA requested, but no CUDA GPU is available on this system.")
        device = torch.device("cuda")
    elif device_preference == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    module = loaded.module.to(device)
    module.eval()

    try:
        sample_input = torch.randn(*resolved_shape, device=device)
    except Exception as exc:
        raise ProfilingError(f"Failed to create input tensor with shape {resolved_shape}: {exc}") from exc

    # Verify forward pass before timing
    try:
        with torch.no_grad():
            _ = module(sample_input)
    except Exception as exc:
        raise ProfilingError(
            f"Model forward pass failed for input shape {resolved_shape}: {exc}"
        ) from exc

    estimated_macs, estimated_flops = _estimate_macs_and_flops(module, sample_input)

    # Warm-up iterations
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = module(sample_input)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # Memory & timed runs
    peak_memory_mb: float | None = None
    memory_note = "Measured via Python tracemalloc peak delta (CPU)"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        memory_note = "Measured via torch.cuda.max_memory_allocated (GPU)"
    else:
        tracemalloc.start()

    latencies_ms: list[float] = []
    try:
        with torch.no_grad():
            for _ in range(benchmark_runs):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                _ = module(sample_input)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                latencies_ms.append(round(elapsed_ms, 4))

        if device.type == "cuda":
            peak_memory_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 4)
        else:
            _, peak_bytes = tracemalloc.get_traced_memory()
            peak_memory_mb = round(peak_bytes / (1024 * 1024), 4)
    finally:
        if device.type != "cuda" and tracemalloc.is_tracing():
            tracemalloc.stop()

    avg_latency = round(statistics.mean(latencies_ms), 4)
    median_latency = round(statistics.median(latencies_ms), 4)
    min_latency = round(min(latencies_ms), 4)
    max_latency = round(max(latencies_ms), 4)
    batch_size = resolved_shape[0]
    throughput_fps = round(batch_size / (avg_latency / 1000.0), 2) if avg_latency > 0 else 0.0

    total_params = sum(p.numel() for p in module.parameters())
    hardware_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else f"{platform.processor() or platform.machine()} (CPU)"
    )

    return {
        "device": device.type,
        "hardware_name": hardware_name,
        "torch_version": torch.__version__,
        "input_shape": resolved_shape,
        "warmup_runs": warmup_runs,
        "benchmark_runs": benchmark_runs,
        "total_parameters": total_params,
        "disk_size_mb": round(file_size_bytes / (1024 * 1024), 4),
        "estimated_macs": estimated_macs,
        "estimated_flops": estimated_flops,
        "avg_latency_ms": avg_latency,
        "median_latency_ms": median_latency,
        "min_latency_ms": min_latency,
        "max_latency_ms": max_latency,
        "throughput_fps": throughput_fps,
        "peak_memory_mb": peak_memory_mb,
        "memory_note": memory_note,
        "run_latencies_ms": latencies_ms,
    }
