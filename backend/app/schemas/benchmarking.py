from typing import Literal
from pydantic import BaseModel, Field


class ProfileRequest(BaseModel):
    input_shape: list[int] | None = Field(
        default=None,
        description="Optional input tensor shape, e.g. [1, 3, 224, 224]",
    )
    warmup_runs: int = Field(default=5, ge=0, le=100)
    benchmark_runs: int = Field(default=20, ge=1, le=500)
    device: Literal["auto", "cpu", "cuda"] = "auto"


class ProfileResponse(BaseModel):
    device: str
    hardware_name: str
    torch_version: str
    input_shape: list[int]
    warmup_runs: int
    benchmark_runs: int
    total_parameters: int
    disk_size_mb: float
    estimated_macs: int | None = None
    estimated_flops: int | None = None
    avg_latency_ms: float
    median_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    throughput_fps: float
    peak_memory_mb: float | None = None
    memory_note: str
    run_latencies_ms: list[float]
