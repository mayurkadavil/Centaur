"""SQLite trial logger for hyperparameter optimization history and best-trial lookup."""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TrialLogger:
    """Persists trial hyperparameters, metrics, and costs in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS trials (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        trial_number INTEGER NOT NULL,
                        source TEXT NOT NULL,
                        params_json TEXT NOT NULL,
                        status TEXT NOT NULL,
                        val_loss REAL,
                        train_loss REAL,
                        steps_completed INTEGER,
                        duration_sec REAL,
                        runpod_cost_usd REAL,
                        advisor_cost_usd REAL,
                        error TEXT,
                        created_at TEXT NOT NULL
                    )
                    """
                )

    def log_trial(
        self,
        trial_number: int,
        source: str,
        params: dict[str, Any],
        status: str,
        val_loss: float | None = None,
        train_loss: float | None = None,
        steps_completed: int | None = None,
        duration_sec: float | None = None,
        runpod_cost_usd: float | None = None,
        advisor_cost_usd: float | None = None,
        error: str | None = None,
    ) -> int:
        safe_val_loss = (
            float(val_loss)
            if isinstance(val_loss, (int, float)) and not isinstance(val_loss, bool) and math.isfinite(float(val_loss))
            else None
        )
        safe_train_loss = (
            float(train_loss)
            if isinstance(train_loss, (int, float)) and not isinstance(train_loss, bool) and math.isfinite(float(train_loss))
            else None
        )
        with contextlib.closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO trials (
                        trial_number, source, params_json, status, val_loss, train_loss,
                        steps_completed, duration_sec, runpod_cost_usd, advisor_cost_usd,
                        error, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(trial_number),
                        str(source),
                        json.dumps(params, sort_keys=True),
                        str(status),
                        safe_val_loss,
                        safe_train_loss,
                        steps_completed,
                        duration_sec,
                        runpod_cost_usd,
                        advisor_cost_usd,
                        error,
                        _utc_now_iso(),
                    ),
                )
                return int(cur.lastrowid)

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "trial_number": row["trial_number"],
            "source": row["source"],
            "params": json.loads(row["params_json"]),
            "status": row["status"],
            "val_loss": row["val_loss"],
            "train_loss": row["train_loss"],
            "steps_completed": row["steps_completed"],
            "duration_sec": row["duration_sec"],
            "runpod_cost_usd": row["runpod_cost_usd"],
            "advisor_cost_usd": row["advisor_cost_usd"],
            "error": row["error"],
            "created_at": row["created_at"],
        }

    def get_history(self) -> list[dict[str, Any]]:
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM trials ORDER BY trial_number ASC, id ASC"
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_best_trial(self) -> dict[str, Any] | None:
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT * FROM trials
                WHERE status = 'completed' AND val_loss IS NOT NULL
                ORDER BY val_loss ASC, trial_number ASC
                LIMIT 1
                """
            ).fetchone()
            return self._row_to_dict(row) if row else None
