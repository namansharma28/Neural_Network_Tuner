import json
from pathlib import Path
from typing import Any

from app.database.connection import db_session


def get_dashboard_summary(db_path: Path | None = None) -> dict[str, Any]:
    """Fetch real aggregate metrics and recent experiments from SQLite."""
    with db_session(db_path) as conn:
        total_models = conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
        total_experiments = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
        successful_experiments = conn.execute(
            "SELECT COUNT(*) FROM experiments WHERE status = 'completed'"
        ).fetchone()[0]
        avg_row = conn.execute(
            """
            SELECT AVG(size_reduction_pct)
            FROM experiments
            WHERE status = 'completed' AND size_reduction_pct IS NOT NULL
            """
        ).fetchone()[0]

        recent_rows = conn.execute(
            """
            SELECT
                e.id,
                e.model_id,
                m.name AS model_name,
                e.technique,
                e.status,
                e.size_reduction_pct,
                e.created_at
            FROM experiments e
            JOIN models m ON m.id = e.model_id
            ORDER BY e.created_at DESC, e.id DESC
            LIMIT 10
            """
        ).fetchall()

        return {
            "total_models": total_models,
            "total_experiments": total_experiments,
            "successful_experiments": successful_experiments,
            "avg_size_reduction_pct": round(float(avg_row), 2) if avg_row is not None else 0.0,
            "recent_experiments": [dict(row) for row in recent_rows],
        }


def _serialize_model_row(row: Any, include_analysis: bool = False) -> dict[str, Any]:
    data = {
        "id": row["id"],
        "name": row["name"],
        "filename": row["filename"],
        "file_size_bytes": row["file_size_bytes"],
        "framework": row["framework"],
        "architecture": row["architecture"],
        "total_params": row["total_params"],
        "trainable_params": row["trainable_params"],
        "non_trainable_params": row["non_trainable_params"],
        "num_layers": row["num_layers"],
        "status": row["status"],
        "created_at": row["created_at"],
    }
    if include_analysis:
        raw_json = row["analysis_json"]
        data["analysis"] = json.loads(raw_json) if raw_json else None
    return data


def create_model_record(
    *,
    name: str,
    filename: str,
    file_path: str,
    file_size_bytes: int,
    architecture: str,
    total_params: int,
    trainable_params: int,
    non_trainable_params: int,
    num_layers: int,
    analysis: dict[str, Any],
    status: str = "analyzed",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Insert a newly uploaded and analyzed model record."""
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO models (
                name, filename, file_path, file_size_bytes, framework,
                architecture, total_params, trainable_params, non_trainable_params,
                num_layers, analysis_json, status
            )
            VALUES (?, ?, ?, ?, 'pytorch', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                filename,
                file_path,
                file_size_bytes,
                architecture,
                total_params,
                trainable_params,
                non_trainable_params,
                num_layers,
                json.dumps(analysis),
                status,
            ),
        )
        model_id = cursor.lastrowid
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        return _serialize_model_row(row, include_analysis=True)


def list_models(db_path: Path | None = None) -> list[dict[str, Any]]:
    """List all uploaded models ordered newest first."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM models ORDER BY created_at DESC, id DESC"
        ).fetchall()
        return [_serialize_model_row(row, include_analysis=False) for row in rows]


def get_model_by_id(
    model_id: int,
    include_analysis: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Fetch a single model by ID (without exposing internal file_path)."""
    with db_session(db_path) as conn:
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        if row is None:
            return None
        return _serialize_model_row(row, include_analysis=include_analysis)


def get_model_internal_path(model_id: int, db_path: Path | None = None) -> str | None:
    """Internal helper to fetch the stored file path for backend ML services."""
    with db_session(db_path) as conn:
        row = conn.execute("SELECT file_path FROM models WHERE id = ?", (model_id,)).fetchone()
        return row["file_path"] if row is not None else None


def update_model_analysis(
    model_id: int,
    *,
    architecture: str,
    total_params: int,
    trainable_params: int,
    non_trainable_params: int,
    num_layers: int,
    analysis: dict[str, Any],
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Update a model's architecture analysis in SQLite."""
    with db_session(db_path) as conn:
        conn.execute(
            """
            UPDATE models
            SET architecture = ?, total_params = ?, trainable_params = ?,
                non_trainable_params = ?, num_layers = ?, analysis_json = ?,
                status = 'analyzed'
            WHERE id = ?
            """,
            (
                architecture,
                total_params,
                trainable_params,
                non_trainable_params,
                num_layers,
                json.dumps(analysis),
                model_id,
            ),
        )
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        return _serialize_model_row(row, include_analysis=True) if row is not None else None


def get_model_profile(model_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch stored performance profile JSON for a model."""
    with db_session(db_path) as conn:
        row = conn.execute("SELECT profile_json FROM models WHERE id = ?", (model_id,)).fetchone()
        if row is None or not row["profile_json"]:
            return None
        return json.loads(row["profile_json"])


def save_model_profile(
    model_id: int,
    profile: dict[str, Any],
    db_path: Path | None = None,
) -> None:
    """Persist performance profile JSON for a model."""
    with db_session(db_path) as conn:
        conn.execute(
            "UPDATE models SET profile_json = ? WHERE id = ?",
            (json.dumps(profile), model_id),
        )


def delete_model_record(model_id: int, db_path: Path | None = None) -> str | None:
    """Delete a model record and return its internal file_path for cleanup."""
    with db_session(db_path) as conn:
        row = conn.execute("SELECT file_path FROM models WHERE id = ?", (model_id,)).fetchone()
        if row is None:
            return None
        file_path = row["file_path"]
        conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
        return file_path


def _serialize_experiment_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "model_id": row["model_id"],
        "model_name": row["model_name"] if "model_name" in row.keys() else None,
        "technique": row["technique"],
        "config": json.loads(row["config_json"]) if row["config_json"] else {},
        "status": row["status"],
        "progress_pct": row["progress_pct"],
        "original_size_bytes": row["original_size_bytes"],
        "optimized_size_bytes": row["optimized_size_bytes"],
        "size_reduction_pct": row["size_reduction_pct"],
        "original_latency_ms": row["original_latency_ms"],
        "optimized_latency_ms": row["optimized_latency_ms"],
        "original_accuracy": row["original_accuracy"],
        "optimized_accuracy": row["optimized_accuracy"],
        "has_artifact": bool(row["optimized_model_path"]),
        "result": json.loads(row["result_json"]) if row["result_json"] else None,
        "error_message": row["error_message"],
        "created_at": row["created_at"],
        "completed_at": row["completed_at"],
    }


def create_experiment_record(
    *,
    model_id: int,
    technique: str,
    config: dict[str, Any],
    original_size_bytes: int,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Create a pending experiment record."""
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO experiments (
                model_id, technique, config_json, status, progress_pct, original_size_bytes
            )
            VALUES (?, ?, ?, 'pending', 0, ?)
            """,
            (model_id, technique, json.dumps(config), original_size_bytes),
        )
        exp_id = cursor.lastrowid
        row = conn.execute(
            """
            SELECT e.*, m.name AS model_name
            FROM experiments e
            JOIN models m ON m.id = e.model_id
            WHERE e.id = ?
            """,
            (exp_id,),
        ).fetchone()
        return _serialize_experiment_row(row)


def update_experiment_progress(
    exp_id: int,
    *,
    status: str,
    progress_pct: int,
    result: dict[str, Any] | None = None,
    db_path: Path | None = None,
) -> None:
    """Update status, progress percentage, and optional partial result JSON."""
    with db_session(db_path) as conn:
        if result is not None:
            conn.execute(
                "UPDATE experiments SET status = ?, progress_pct = ?, result_json = ? WHERE id = ?",
                (status, progress_pct, json.dumps(result), exp_id),
            )
        else:
            conn.execute(
                "UPDATE experiments SET status = ?, progress_pct = ? WHERE id = ?",
                (status, progress_pct, exp_id),
            )


def complete_experiment_record(
    exp_id: int,
    *,
    optimized_size_bytes: int,
    size_reduction_pct: float,
    original_latency_ms: float | None,
    optimized_latency_ms: float | None,
    original_accuracy: float | None,
    optimized_accuracy: float | None,
    optimized_model_path: str,
    result: dict[str, Any],
    db_path: Path | None = None,
) -> None:
    """Mark an experiment as completed with measured metrics."""
    with db_session(db_path) as conn:
        conn.execute(
            """
            UPDATE experiments
            SET status = 'completed',
                progress_pct = 100,
                optimized_size_bytes = ?,
                size_reduction_pct = ?,
                original_latency_ms = ?,
                optimized_latency_ms = ?,
                original_accuracy = ?,
                optimized_accuracy = ?,
                optimized_model_path = ?,
                result_json = ?,
                completed_at = datetime('now')
            WHERE id = ?
            """,
            (
                optimized_size_bytes,
                size_reduction_pct,
                original_latency_ms,
                optimized_latency_ms,
                original_accuracy,
                optimized_accuracy,
                optimized_model_path,
                json.dumps(result),
                exp_id,
            ),
        )


def fail_experiment_record(
    exp_id: int,
    error_message: str,
    db_path: Path | None = None,
) -> None:
    """Mark an experiment as failed with an error message."""
    with db_session(db_path) as conn:
        conn.execute(
            """
            UPDATE experiments
            SET status = 'failed',
                error_message = ?,
                completed_at = datetime('now')
            WHERE id = ?
            """,
            (error_message, exp_id),
        )


def get_experiment_by_id(exp_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch a single experiment by ID."""
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT e.*, m.name AS model_name
            FROM experiments e
            JOIN models m ON m.id = e.model_id
            WHERE e.id = ?
            """,
            (exp_id,),
        ).fetchone()
        return _serialize_experiment_row(row) if row is not None else None


def get_experiment_artifact_path(exp_id: int, db_path: Path | None = None) -> str | None:
    """Internal helper to fetch the saved optimized model path."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT optimized_model_path FROM experiments WHERE id = ?",
            (exp_id,),
        ).fetchone()
        return row["optimized_model_path"] if row is not None else None


def list_experiments(
    *,
    model_id: int | None = None,
    status: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """List optimization experiments ordered newest first, with optional filters."""
    clauses: list[str] = []
    params: list[Any] = []
    if model_id is not None:
        clauses.append("e.model_id = ?")
        params.append(model_id)
    if status is not None:
        clauses.append("e.status = ?")
        params.append(status)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with db_session(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT e.*, m.name AS model_name
            FROM experiments e
            JOIN models m ON m.id = e.model_id
            {where_sql}
            ORDER BY e.created_at DESC, e.id DESC
            """,
            params,
        ).fetchall()
        return [_serialize_experiment_row(row) for row in rows]


def delete_experiment_record(exp_id: int, db_path: Path | None = None) -> tuple[bool, str | None]:
    """Delete an experiment record and return (existed, optimized_model_path)."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT optimized_model_path FROM experiments WHERE id = ?",
            (exp_id,),
        ).fetchone()
        if row is None:
            return False, None
        artifact_path = row["optimized_model_path"]
        conn.execute("DELETE FROM experiments WHERE id = ?", (exp_id,))
        return True, artifact_path
