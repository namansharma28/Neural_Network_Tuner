from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse

from app.core.config import settings
from app.core.security import SecurityValidationError, safe_resolve_path
from app.database.repository import (
    complete_experiment_record,
    create_experiment_record,
    fail_experiment_record,
    get_experiment_artifact_path,
    get_experiment_by_id,
    get_model_by_id,
    get_model_internal_path,
    list_experiments,
    update_experiment_progress,
)
from app.schemas.optimization import ExperimentResponse, OptimizationRunRequest
from app.services.fine_tuning import FineTuningError, fine_tune_model
from app.services.model_loader import (
    LoadedModelResult,
    ModelLoadError,
    SUPPORTED_ARCHITECTURES,
    load_pytorch_model,
)
from app.services.profiler import profile_loaded_model
from app.services.pruning import PruningError, apply_structured_pruning, apply_unstructured_pruning
from app.services.quantization import QuantizationError, apply_quantization

router = APIRouter(prefix="/optimization", tags=["optimization"])


def _resolve_dataset_path(req: OptimizationRunRequest) -> Path | None:
    if req.dataset_source == "uploaded":
        if not req.dataset_filename:
            raise FineTuningError("dataset_filename is required when dataset_source is 'uploaded'.")
        resolved = safe_resolve_path(settings.DATASETS_DIR, req.dataset_filename)
        if not resolved.exists():
            raise FineTuningError(f"Uploaded dataset '{req.dataset_filename}' not found.")
        return resolved
    return None


def _run_optimization_job(
    exp_id: int,
    model_path: Path,
    arch: str | None,
    orig_size_bytes: int,
    req: OptimizationRunRequest,
) -> None:
    """Execute single or chained optimization techniques in background with live progress."""
    try:
        update_experiment_progress(exp_id, status="running", progress_pct=10)
        loaded = load_pytorch_model(model_path, architecture=arch)
        if loaded.module is None:
            raise ModelLoadError("Cannot optimize a raw state_dict without an architecture.")

        input_shape = list(loaded.input_shape) if loaded.input_shape else None
        original_latency_ms: float | None = None
        if input_shape:
            orig_prof = profile_loaded_model(
                loaded,
                file_size_bytes=orig_size_bytes,
                input_shape=input_shape,
                warmup_runs=2,
                benchmark_runs=10,
                device_preference="cpu",
            )
            original_latency_ms = orig_prof["avg_latency_ms"]

        update_experiment_progress(exp_id, status="running", progress_pct=25)
        settings.ensure_directories()
        ext = (
            ".pt"
            if req.technique in {"quantization", "structured_pruning", "chained_pipeline"}
            else ".pth"
        )
        save_path = safe_resolve_path(
            settings.OPTIMIZED_DIR,
            f"exp_{exp_id}_{req.technique}{ext}",
        )

        dataset_path = _resolve_dataset_path(req)
        result_payload: dict[str, Any] = {}
        optimized_module = None
        orig_acc: float | None = None
        opt_acc: float | None = None

        def _make_epoch_cb(base_pct: int, span_pct: int, extra: dict[str, Any] | None = None):
            live_history: list[dict[str, Any]] = []

            def _on_epoch(ep: int, total_ep: int, metrics: dict[str, Any]) -> None:
                live_history.append(metrics)
                pct = base_pct + int((ep / total_ep) * span_pct)
                partial = {"history": live_history}
                if extra:
                    partial.update(extra)
                update_experiment_progress(
                    exp_id,
                    status="running",
                    progress_pct=min(pct, 88),
                    result=partial,
                )

            return _on_epoch

        if req.technique == "unstructured_pruning":
            res = apply_unstructured_pruning(
                loaded.module,
                amount=req.amount,
                method=req.pruning_method,
                target_layers=req.target_layers,
                save_path=save_path,
            )
            optimized_module = res.pop("model")
            result_payload = res

        elif req.technique == "structured_pruning":
            res = apply_structured_pruning(
                loaded.module,
                amount=req.amount,
                norm_order=req.norm_order,
                physically_compact=req.physically_compact,
                save_path=save_path,
            )
            optimized_module = res.pop("model")
            result_payload = res

        elif req.technique == "quantization":
            res = apply_quantization(
                loaded.module,
                mode=req.quantization_mode,
                input_shape=input_shape,
                calibration_batches=req.calibration_batches,
                save_path=save_path,
            )
            optimized_module = res.pop("model")
            result_payload = res

        elif req.technique == "fine_tuning":
            if not input_shape:
                raise FineTuningError("A known input_shape is required for fine-tuning.")
            res = fine_tune_model(
                loaded.module,
                input_shape=input_shape,
                dataset_source=req.dataset_source,
                dataset_path=dataset_path,
                epochs=req.epochs,
                learning_rate=req.learning_rate,
                batch_size=req.batch_size,
                optimizer_name=req.optimizer_name,
                save_path=save_path,
                progress_callback=_make_epoch_cb(30, 55),
            )
            optimized_module = res.pop("model")
            opt_acc = res.get("final_val_acc")
            result_payload = res

        elif req.technique == "chained_pipeline":
            current_module = loaded.module
            stages: list[dict[str, Any]] = []

            # Stage 1: Optional Pruning
            if req.pipeline_pruning_type == "unstructured_pruning":
                p_res = apply_unstructured_pruning(
                    current_module,
                    amount=req.amount,
                    method=req.pruning_method,
                    target_layers=req.target_layers,
                    save_path=None if (req.pipeline_fine_tune or req.pipeline_quantize) else save_path,
                )
                current_module = p_res.pop("model")
                stages.append({"stage": "unstructured_pruning", **p_res})
                result_payload["sparsity_pct"] = p_res["sparsity_pct"]
                result_payload["original_total_params"] = p_res["original_total_params"]
                result_payload["remaining_total_params"] = p_res["remaining_total_params"]
                result_payload["original_nonzero_params"] = p_res["original_nonzero_params"]
                result_payload["remaining_nonzero_params"] = p_res["remaining_nonzero_params"]
            elif req.pipeline_pruning_type == "structured_pruning":
                p_res = apply_structured_pruning(
                    current_module,
                    amount=req.amount,
                    norm_order=req.norm_order,
                    physically_compact=req.physically_compact,
                    save_path=None if (req.pipeline_fine_tune or req.pipeline_quantize) else save_path,
                )
                current_module = p_res.pop("model")
                stages.append({"stage": "structured_pruning", **p_res})
                result_payload["sparsity_pct"] = p_res["sparsity_pct"]
                result_payload["original_total_params"] = p_res["original_total_params"]
                result_payload["remaining_total_params"] = p_res["remaining_total_params"]
                result_payload["original_nonzero_params"] = p_res["original_nonzero_params"]
                result_payload["remaining_nonzero_params"] = p_res["remaining_nonzero_params"]

            update_experiment_progress(exp_id, status="running", progress_pct=45)

            # Stage 2: Optional Fine-Tuning
            if req.pipeline_fine_tune:
                if not input_shape:
                    raise FineTuningError("A known input_shape is required for fine-tuning.")
                ft_res = fine_tune_model(
                    current_module,
                    input_shape=input_shape,
                    dataset_source=req.dataset_source,
                    dataset_path=dataset_path,
                    epochs=req.epochs,
                    learning_rate=req.learning_rate,
                    batch_size=req.batch_size,
                    optimizer_name=req.optimizer_name,
                    save_path=None if req.pipeline_quantize else save_path,
                    progress_callback=_make_epoch_cb(45, 30, {"stages": stages}),
                )
                current_module = ft_res.pop("model")
                opt_acc = ft_res.get("final_val_acc")
                stages.append({"stage": "fine_tuning", **ft_res})
                result_payload["history"] = ft_res["history"]
                result_payload["final_val_acc"] = ft_res["final_val_acc"]

            update_experiment_progress(exp_id, status="running", progress_pct=80)

            # Stage 3: Optional Quantization
            if req.pipeline_quantize:
                q_res = apply_quantization(
                    current_module,
                    mode=req.quantization_mode,
                    input_shape=input_shape,
                    calibration_batches=req.calibration_batches,
                    save_path=save_path,
                )
                current_module = q_res.pop("model")
                stages.append({"stage": "quantization", **q_res})
                result_payload["original_precision"] = q_res["original_precision"]
                result_payload["optimized_precision"] = q_res["optimized_precision"]

            optimized_module = current_module
            result_payload["stages"] = stages
            result_payload["note"] = "Executed chained pipeline: " + " -> ".join(
                s["stage"].replace("_", " ") for s in stages
            )

        update_experiment_progress(exp_id, status="running", progress_pct=90)
        optimized_size_bytes = save_path.stat().st_size if save_path.exists() else orig_size_bytes
        size_reduction_pct = (
            round(((orig_size_bytes - optimized_size_bytes) / orig_size_bytes) * 100.0, 2)
            if orig_size_bytes > 0
            else 0.0
        )

        optimized_latency_ms: float | None = None
        if optimized_module is not None and input_shape:
            opt_loaded = LoadedModelResult(
                module=optimized_module,
                state_dict=None,
                load_mode="optimized",
                architecture=loaded.architecture,
                input_shape=tuple(input_shape),
            )
            opt_prof = profile_loaded_model(
                opt_loaded,
                file_size_bytes=optimized_size_bytes,
                input_shape=input_shape,
                warmup_runs=2,
                benchmark_runs=10,
                device_preference="cpu",
            )
            optimized_latency_ms = opt_prof["avg_latency_ms"]

        complete_experiment_record(
            exp_id,
            optimized_size_bytes=optimized_size_bytes,
            size_reduction_pct=size_reduction_pct,
            original_latency_ms=original_latency_ms,
            optimized_latency_ms=optimized_latency_ms,
            original_accuracy=orig_acc,
            optimized_accuracy=opt_acc,
            optimized_model_path=str(save_path),
            result=result_payload,
        )
    except (SecurityValidationError, ModelLoadError, PruningError, QuantizationError, FineTuningError, Exception) as exc:
        fail_experiment_record(exp_id, str(exc))


@router.post("/run", response_model=ExperimentResponse, status_code=202)
def start_optimization(
    req: OptimizationRunRequest,
    background_tasks: BackgroundTasks,
) -> ExperimentResponse:
    """Validate target model (or source experiment) and launch optimization in the background."""
    record = get_model_by_id(req.model_id, include_analysis=False)
    internal_path = get_model_internal_path(req.model_id)
    if record is None or internal_path is None:
        raise HTTPException(status_code=404, detail="Model not found.")

    if record["architecture"] == "state_dict (unspecified)":
        raise HTTPException(
            status_code=400,
            detail="Cannot optimize a raw state_dict without an architecture. Re-analyze the model with a matching architecture first.",
        )

    if record["architecture"] == "torchscript":
        raise HTTPException(
            status_code=400,
            detail="TorchScript archives cannot be pruned, quantized, or fine-tuned directly. Upload a state_dict paired with a supported architecture.",
        )

    try:
        if req.source_experiment_id is not None:
            src_exp = get_experiment_by_id(req.source_experiment_id)
            src_artifact = get_experiment_artifact_path(req.source_experiment_id)
            if src_exp is None or src_exp["model_id"] != req.model_id or not src_artifact:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid source_experiment_id for this model.",
                )
            model_path = safe_resolve_path(settings.OPTIMIZED_DIR, src_artifact)
            if model_path.suffix.lower() != ".pth":
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Selected source experiment produced a TorchScript/quantized .pt archive, "
                        "which cannot be chained further. Use 'Chained Pipeline' instead or chain from a .pth experiment."
                    ),
                )
            base_size_bytes = model_path.stat().st_size
        else:
            model_path = safe_resolve_path(settings.UPLOAD_DIR, internal_path)
            base_size_bytes = record["file_size_bytes"]
    except SecurityValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    arch = record["architecture"] if record["architecture"] in SUPPORTED_ARCHITECTURES else None
    exp = create_experiment_record(
        model_id=req.model_id,
        technique=req.technique,
        config=req.model_dump(exclude={"model_id", "technique"}),
        original_size_bytes=base_size_bytes,
    )

    background_tasks.add_task(
        _run_optimization_job,
        exp["id"],
        model_path,
        arch,
        base_size_bytes,
        req,
    )
    return ExperimentResponse(**exp)


@router.get("/experiments", response_model=list[ExperimentResponse])
def get_experiments() -> list[ExperimentResponse]:
    """List all optimization experiments."""
    return [ExperimentResponse(**item) for item in list_experiments()]


@router.get("/experiments/{experiment_id}", response_model=ExperimentResponse)
def get_experiment_detail(experiment_id: int) -> ExperimentResponse:
    """Get status, progress, and metrics for a specific optimization experiment."""
    exp = get_experiment_by_id(experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return ExperimentResponse(**exp)


@router.get("/download/{experiment_id}")
def download_optimized_model(experiment_id: int) -> FileResponse:
    """Download the optimized model artifact produced by a completed experiment."""
    artifact_path = get_experiment_artifact_path(experiment_id)
    if not artifact_path:
        raise HTTPException(status_code=404, detail="Optimized model artifact not found.")

    try:
        resolved = safe_resolve_path(settings.OPTIMIZED_DIR, artifact_path)
    except SecurityValidationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    if not resolved.exists():
        raise HTTPException(status_code=404, detail="Optimized model file no longer exists on disk.")

    return FileResponse(
        path=str(resolved),
        filename=resolved.name,
        media_type="application/octet-stream",
    )
