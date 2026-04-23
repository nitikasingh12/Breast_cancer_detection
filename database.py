import sqlite3
import json
from datetime import datetime

DB_PATH = "predictions.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Rows behave like dicts
    return conn


def init_db():
    """Create tables if they don't exist."""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   TEXT    NOT NULL,
                features    TEXT    NOT NULL,   -- JSON array of 30 floats
                prediction  TEXT    NOT NULL,   -- 'malignant' or 'benign'
                prob_malignant REAL NOT NULL,
                prob_benign    REAL NOT NULL
            )
        """)
        conn.commit()
    print("✅ Database initialised.")


def log_prediction(features: list, prediction: str, prob_malignant: float, prob_benign: float) -> int:
    """Insert a prediction record and return its new ID."""
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (timestamp, features, prediction, prob_malignant, prob_benign)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                datetime.utcnow().isoformat(),
                json.dumps(features),
                prediction,
                prob_malignant,
                prob_benign,
            ),
        )
        conn.commit()
        return cursor.lastrowid


def get_all_predictions(limit: int = 100, offset: int = 0) -> list[dict]:
    """Return the most recent predictions."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, prediction, prob_malignant, prob_benign
            FROM predictions
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
        return [dict(r) for r in rows]


def get_prediction_by_id(prediction_id: int) -> dict | None:
    """Return a single prediction with its full feature vector."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["features"] = json.loads(result["features"])
        return result


def get_stats() -> dict:
    """Return aggregate counts and probability averages."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*)                          AS total,
                SUM(prediction = 'malignant')     AS malignant_count,
                SUM(prediction = 'benign')        AS benign_count,
                ROUND(AVG(prob_malignant), 4)     AS avg_prob_malignant,
                ROUND(AVG(prob_benign),    4)     AS avg_prob_benign
            FROM predictions
            """
        ).fetchone()
        return dict(row)


def delete_prediction(prediction_id: int) -> bool:
    """Delete a record by ID. Returns True if a row was deleted."""
    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM predictions WHERE id = ?", (prediction_id,)
        )
        conn.commit()
        return cursor.rowcount > 0
