from typing import Any


def _bytes_to_mb(size_bytes: int | None) -> float | None:
    if size_bytes is None:
        return None
    return round(size_bytes / (1024 * 1024), 4)


def _pct_improvement(before: float | None, after: float | None, lower_is_better: bool = True) -> float | None:
    if before is None or after is None or before == 0:
        return None
    if lower_is_better:
        return round(((before - after) / before) * 100.0, 2)
    return round(((after - before) / before) * 100.0, 2)


def build_experiment_comparison(experiment: dict[str, Any]) -> dict[str, Any]:
    """
    Build a structured original-vs-optimized comparison payload from real
    persisted experiment measurements.
    """
    orig_size_mb = _bytes_to_mb(experiment.get("original_size_bytes"))
    opt_size_mb = _bytes_to_mb(experiment.get("optimized_size_bytes"))
    orig_lat = experiment.get("original_latency_ms")
    opt_lat = experiment.get("optimized_latency_ms")
    orig_acc = experiment.get("original_accuracy")
    opt_acc = experiment.get("optimized_accuracy")

    result = experiment.get("result") or {}
    orig_params = result.get("original_total_params")
    opt_params = result.get("remaining_total_params")
    orig_nonzero = result.get("original_nonzero_params")
    opt_nonzero = result.get("remaining_nonzero_params")

    metrics: list[dict[str, Any]] = [
        {
            "metric": "Model Size (MB)",
            "original": orig_size_mb,
            "optimized": opt_size_mb,
            "improvement_pct": experiment.get("size_reduction_pct"),
            "unit": "MB",
        },
        {
            "metric": "Avg Latency (ms)",
            "original": orig_lat,
            "optimized": opt_lat,
            "improvement_pct": _pct_improvement(orig_lat, opt_lat, lower_is_better=True),
            "unit": "ms",
        },
    ]

    if orig_params is not None and opt_params is not None:
        metrics.append(
            {
                "metric": "Total Parameters",
                "original": orig_params,
                "optimized": opt_params,
                "improvement_pct": _pct_improvement(float(orig_params), float(opt_params), lower_is_better=True),
                "unit": "params",
            }
        )

    if orig_nonzero is not None and opt_nonzero is not None:
        metrics.append(
            {
                "metric": "Nonzero Parameters",
                "original": orig_nonzero,
                "optimized": opt_nonzero,
                "improvement_pct": _pct_improvement(float(orig_nonzero), float(opt_nonzero), lower_is_better=True),
                "unit": "params",
            }
        )

    if orig_acc is not None or opt_acc is not None:
        metrics.append(
            {
                "metric": "Validation Accuracy (%)",
                "original": orig_acc,
                "optimized": opt_acc,
                "improvement_pct": _pct_improvement(orig_acc, opt_acc, lower_is_better=False),
                "unit": "%",
            }
        )

    return {
        "experiment": experiment,
        "latency_speedup_pct": _pct_improvement(orig_lat, opt_lat, lower_is_better=True),
        "size_reduction_pct": experiment.get("size_reduction_pct"),
        "metrics": metrics,
    }
