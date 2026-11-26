"""SQLite storage for the prediction history.

Every prediction is saved with its inputs, so the history page can show it and the
monitoring page can compare it with the training data (data drift).
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Dict

import pandas as pd

from src import config


def _feature_columns_sql() -> str:
    parts = []
    for col in config.FEATURES:
        if col == "SeniorCitizen":
            kind = "INTEGER"
        elif col in config.NUMERIC_FEATURES:
            kind = "REAL"
        else:
            kind = "TEXT"
        parts.append(f'"{col}" {kind}')
    return ", ".join(parts)


def _connect() -> sqlite3.Connection:
    path = config.db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            {_feature_columns_sql()},
            probability REAL NOT NULL,
            prediction INTEGER NOT NULL,
            label TEXT NOT NULL,
            model_version TEXT
        )
        """
    )
    return conn


def log_prediction(record: Dict, result: Dict) -> int:
    """Save one prediction. `record` must be a normalized customer record."""
    columns = ["created_at"] + config.FEATURES + ["probability", "prediction", "label", "model_version"]
    values = (
        [datetime.now(timezone.utc).isoformat(timespec="seconds")]
        + [record[c] for c in config.FEATURES]
        + [result["probability"], result["prediction"], result["label"], result.get("model_version")]
    )
    quoted = ", ".join(f'"{c}"' for c in columns)
    placeholders = ", ".join("?" for _ in columns)
    with closing(_connect()) as conn:
        with conn:
            cur = conn.execute(f"INSERT INTO predictions ({quoted}) VALUES ({placeholders})", values)
            return int(cur.lastrowid)


def get_history(limit: int = 500) -> pd.DataFrame:
    """Most recent predictions first."""
    with closing(_connect()) as conn:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", conn, params=(int(limit),))


def count() -> int:
    with closing(_connect()) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
