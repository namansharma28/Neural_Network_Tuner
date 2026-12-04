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
