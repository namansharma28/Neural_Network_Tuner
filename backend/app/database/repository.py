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
