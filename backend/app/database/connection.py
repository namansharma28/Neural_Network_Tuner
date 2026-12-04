import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.core.config import settings


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_path TEXT NOT NULL UNIQUE,
    file_size_bytes INTEGER NOT NULL,
    framework TEXT NOT NULL DEFAULT 'pytorch',
    architecture TEXT,
    total_params INTEGER,
    trainable_params INTEGER,
    non_trainable_params INTEGER,
    num_layers INTEGER,
    analysis_json TEXT,
    profile_json TEXT,
    status TEXT NOT NULL DEFAULT 'uploaded',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,
    technique TEXT NOT NULL,
    config_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    original_size_bytes INTEGER,
    optimized_size_bytes INTEGER,
    size_reduction_pct REAL,
    original_latency_ms REAL,
    optimized_latency_ms REAL,
    original_accuracy REAL,
    optimized_accuracy REAL,
    optimized_model_path TEXT,
    progress_pct INTEGER NOT NULL DEFAULT 0,
    result_json TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    completed_at TEXT,
    FOREIGN KEY (model_id) REFERENCES models (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_experiments_model_id ON experiments (model_id);
CREATE INDEX IF NOT EXISTS idx_experiments_status ON experiments (status);
"""


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Create a SQLite connection with row factory and foreign keys enabled."""
    target = db_path or settings.DATABASE_PATH
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success and closes the connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_model_columns(conn: sqlite3.Connection) -> None:
    """Apply additive schema migrations for existing SQLite databases."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(models)").fetchall()}
    migrations = {
        "non_trainable_params": "ALTER TABLE models ADD COLUMN non_trainable_params INTEGER",
        "num_layers": "ALTER TABLE models ADD COLUMN num_layers INTEGER",
        "analysis_json": "ALTER TABLE models ADD COLUMN analysis_json TEXT",
        "profile_json": "ALTER TABLE models ADD COLUMN profile_json TEXT",
    }
    for col, stmt in migrations.items():
        if col not in existing:
            conn.execute(stmt)

    exp_existing = {row[1] for row in conn.execute("PRAGMA table_info(experiments)").fetchall()}
    exp_migrations = {
        "progress_pct": "ALTER TABLE experiments ADD COLUMN progress_pct INTEGER NOT NULL DEFAULT 0",
        "result_json": "ALTER TABLE experiments ADD COLUMN result_json TEXT",
    }
    for col, stmt in exp_migrations.items():
        if col not in exp_existing:
            conn.execute(stmt)


def init_db(db_path: Path | None = None) -> None:
    """Initialize SQLite tables and indexes if they do not exist."""
    with db_session(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _ensure_model_columns(conn)
