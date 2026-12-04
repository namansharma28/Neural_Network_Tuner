from typing import Any, Literal
from pydantic import BaseModel, Field


class OptimizationRunRequest(BaseModel):
    model_id: int
    source_experiment_id: int | None = None
    technique: Literal[
        "unstructured_pruning",
        "structured_pruning",
        "quantization",
        "fine_tuning",
        "chained_pipeline",
    ]
    # Chained pipeline stage options
    pipeline_pruning_type: Literal["unstructured_pruning", "structured_pruning", "none"] = "unstructured_pruning"
    pipeline_fine_tune: bool = True
    pipeline_quantize: bool = True

    # Pruning options
    amount: float = Field(default=0.3, gt=0.0, lt=1.0)
    pruning_method: Literal["l1_global", "l1_local", "random_local"] = "l1_global"
    target_layers: Literal["all", "conv2d", "linear"] = "all"
    norm_order: Literal[1, 2] = 1
    physically_compact: bool = True

    # Quantization options
    quantization_mode: Literal["dynamic_int8", "static_int8"] = "dynamic_int8"
    calibration_batches: int = Field(default=4, ge=1, le=50)

    # Fine-tuning options
    dataset_source: Literal["synthetic_demo", "uploaded"] = "synthetic_demo"
    dataset_filename: str | None = None
    epochs: int = Field(default=3, ge=1, le=50)
    learning_rate: float = Field(default=1e-3, gt=0.0, le=1.0)
    batch_size: int = Field(default=16, ge=1, le=512)
    optimizer_name: Literal["adam", "sgd"] = "adam"


class ExperimentResponse(BaseModel):
    id: int
    model_id: int
    model_name: str | None = None
    technique: str
    config: dict[str, Any]
    status: str
    progress_pct: int
    original_size_bytes: int | None = None
    optimized_size_bytes: int | None = None
    size_reduction_pct: float | None = None
    original_latency_ms: float | None = None
    optimized_latency_ms: float | None = None
    original_accuracy: float | None = None
    optimized_accuracy: float | None = None
    has_artifact: bool = False
    result: dict[str, Any] | None = None
    error_message: str | None = None
    created_at: str
    completed_at: str | None = None
