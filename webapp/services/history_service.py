"""Privacy-preserving SQLite prediction history service.

Stores ONLY the minimum non-identifying information required:
- Prediction timestamp (UTC ISO-8601)
- Predicted Burn Rate (0.0 to 1.0)
- Illustrative category label (Low / Moderate / High)

No names, employee IDs, raw demographic fields, or personally identifying
information are persisted.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class HistoryService:
    """Manages anonymous prediction history stored in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    predicted_burn_rate REAL NOT NULL,
                    category TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record_prediction(self, predicted_burn_rate: float, category: str) -> int:
        """Persist an anonymous prediction record and return its ID."""
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self._get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO prediction_history (created_at, predicted_burn_rate, category)
                VALUES (?, ?, ?)
                """,
                (timestamp, round(float(predicted_burn_rate), 4), str(category)),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch recent anonymous prediction records, newest first."""
        safe_limit = max(1, min(int(limit), 200))
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, predicted_burn_rate, category
                FROM prediction_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_count(self) -> int:
        """Return total count of stored anonymous predictions."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM prediction_history"
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def get_summary(self) -> dict[str, Any]:
        """Return aggregate statistics over anonymous prediction history."""
        with self._get_connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    AVG(predicted_burn_rate) AS avg_rate,
                    MIN(predicted_burn_rate) AS min_rate,
                    MAX(predicted_burn_rate) AS max_rate
                FROM prediction_history
                """
            ).fetchone()
        total = int(row["total"]) if row else 0
        if total == 0:
            return {"total": 0, "avg_rate": None, "min_rate": None, "max_rate": None}
        return {
            "total": total,
            "avg_rate": round(float(row["avg_rate"]), 4),
            "min_rate": round(float(row["min_rate"]), 4),
            "max_rate": round(float(row["max_rate"]), 4),
        }

    def clear_history(self) -> int:
        """Delete all stored anonymous prediction records."""
        with self._get_connection() as conn:
            cur = conn.execute("DELETE FROM prediction_history")
            conn.commit()
            return int(cur.rowcount)
