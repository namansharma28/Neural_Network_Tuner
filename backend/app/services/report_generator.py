import csv
import io
from pathlib import Path
from typing import Any

from app.services.evaluation import build_experiment_comparison


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_simple_pdf(lines: list[str]) -> bytes:
    """
    Generate a clean, valid single-page or multi-page PDF 1.4 document using
    standard Helvetica font without external PDF library dependencies.
    """
    lines_per_page = 46
    pages_lines = [
        lines[i : i + lines_per_page]
        for i in range(0, max(1, len(lines)), lines_per_page)
    ]

    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font (Helvetica)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    page_obj_ids: list[int] = []
    next_id = 4
    page_entries: list[bytes] = []

    for page_lines in pages_lines:
        content_ops = ["BT", "/F1 10 Tf", "50 760 Td", "14 TL"]
        for idx, line in enumerate(page_lines):
            safe = _pdf_escape(line[:95])
            if idx == 0:
                content_ops.append(f"({safe}) Tj")
            else:
                content_ops.append(f"T* ({safe}) Tj")
        content_ops.append("ET")
        stream_bytes = "\n".join(content_ops).encode("latin-1", errors="replace")

        content_id = next_id
        page_id = next_id + 1
        next_id += 2
        page_obj_ids.append(page_id)

        page_entries.append(
            f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )
        page_entries.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\nendobj\n".encode("ascii")
        )

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_ids)} >>\nendobj\n".encode("ascii")
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )
    objects.extend(page_entries)

    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


def generate_experiment_csv(experiment: dict[str, Any], out_path: Path) -> Path:
    """Write a CSV optimization report for a single experiment."""
    comparison = build_experiment_comparison(experiment)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Neural Network Tuner - Optimization Report"])
    writer.writerow(["Experiment ID", experiment["id"]])
    writer.writerow(["Model Name", experiment.get("model_name") or experiment["model_id"]])
    writer.writerow(["Technique", experiment["technique"]])
    writer.writerow(["Status", experiment["status"]])
    writer.writerow(["Created At", experiment["created_at"]])
    writer.writerow(["Completed At", experiment.get("completed_at") or ""])
    writer.writerow([])
    writer.writerow(["Metric", "Original", "Optimized", "Improvement (%)", "Unit"])

    for row in comparison["metrics"]:
        writer.writerow([
            row["metric"],
            row["original"] if row["original"] is not None else "",
            row["optimized"] if row["optimized"] is not None else "",
            row["improvement_pct"] if row["improvement_pct"] is not None else "",
            row["unit"],
        ])

    out_path.write_text(buf.getvalue(), encoding="utf-8")
    return out_path


def generate_all_experiments_csv(experiments: list[dict[str, Any]], out_path: Path) -> Path:
    """Write a summary CSV across all optimization experiments."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Experiment ID",
        "Model Name",
        "Technique",
        "Status",
        "Original Size (Bytes)",
        "Optimized Size (Bytes)",
        "Size Reduction (%)",
        "Original Latency (ms)",
        "Optimized Latency (ms)",
        "Created At",
    ])
    for exp in experiments:
        writer.writerow([
            exp["id"],
            exp.get("model_name") or exp["model_id"],
            exp["technique"],
            exp["status"],
            exp.get("original_size_bytes") or "",
            exp.get("optimized_size_bytes") or "",
            exp.get("size_reduction_pct") if exp.get("size_reduction_pct") is not None else "",
            exp.get("original_latency_ms") if exp.get("original_latency_ms") is not None else "",
            exp.get("optimized_latency_ms") if exp.get("optimized_latency_ms") is not None else "",
            exp["created_at"],
        ])
    out_path.write_text(buf.getvalue(), encoding="utf-8")
    return out_path


def generate_experiment_pdf(experiment: dict[str, Any], out_path: Path) -> Path:
    """Write a formatted PDF optimization report for a single experiment."""
    comparison = build_experiment_comparison(experiment)
    result = experiment.get("result") or {}
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "NEURAL NETWORK TUNER - OPTIMIZATION REPORT",
        "=" * 72,
        f"Experiment ID   : #{experiment['id']}",
        f"Model Name      : {experiment.get('model_name') or experiment['model_id']}",
        f"Technique       : {experiment['technique']}",
        f"Status          : {experiment['status']}",
        f"Created At      : {experiment['created_at']}",
        f"Completed At    : {experiment.get('completed_at') or 'N/A'}",
        "",
        "CONFIGURATION",
        "-" * 72,
    ]
    for k, v in (experiment.get("config") or {}).items():
        lines.append(f"  {k}: {v}")

    lines.extend([
        "",
        "BEFORE VS. AFTER METRICS",
        "-" * 72,
        f"{'Metric':<28} {'Original':<16} {'Optimized':<16} {'Improvement'}",
    ])
    for row in comparison["metrics"]:
        orig = str(row["original"]) if row["original"] is not None else "-"
        opt = str(row["optimized"]) if row["optimized"] is not None else "-"
        imp = f"{row['improvement_pct']}%" if row["improvement_pct"] is not None else "-"
        lines.append(f"{row['metric']:<28} {orig:<16} {opt:<16} {imp}")

    if result.get("note"):
        lines.extend(["", "NOTES", "-" * 72, str(result["note"])])

    out_path.write_bytes(_build_simple_pdf(lines))
    return out_path
