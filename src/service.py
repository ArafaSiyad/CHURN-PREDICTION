"""Business logic shared by the FastAPI backend and the Streamlit app (local mode)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd

from src import config, db, monitoring, predict, stats

MIN_ROWS_FOR_DRIFT = 30


def predict_and_log(record: Dict) -> Dict:
    """Normalize -> predict -> save to the history table -> return the result."""
    rec = predict.normalize_record(record)
    result = predict.predict_records([rec])[0]
    result["model_version"] = predict.model_version()
    result["id"] = db.log_prediction(rec, result)
    return result


def get_history(limit: int = 500) -> pd.DataFrame:
    return db.get_history(limit)


def get_stats() -> Dict:
    return stats.dataset_summary(stats.load_reference())


def get_model_info() -> Dict:
    return predict.model_info()


def get_feature_importance() -> List[Dict]:
    return predict.feature_importance().to_dict("records")


def get_drift(min_rows: int = MIN_ROWS_FOR_DRIFT) -> Dict:
    """Compare saved predictions (current data) with the training snapshot (reference)."""
    current = db.get_history(limit=10_000)
    n_current = len(current)
    if n_current < min_rows:
        return {"status": "insufficient_data", "n_current": n_current, "min_rows": min_rows}

    reference = stats.load_reference()
    table = monitoring.feature_drift(reference[config.FEATURES], current[config.FEATURES])
    return {
        "status": "ok",
        "n_current": n_current,
        "n_reference": int(len(reference)),
        "min_rows": min_rows,
        "summary": monitoring.drift_summary(table),
        "features": table.to_dict("records"),
    }


def report_path() -> Path:
    return config.reports_dir() / "drift_report.html"


def generate_drift_report(min_rows: int = MIN_ROWS_FOR_DRIFT) -> Path:
    current = db.get_history(limit=10_000)
    if len(current) < min_rows:
        raise ValueError(f"Need at least {min_rows} saved predictions to build a drift report (have {len(current)}).")
    reference = stats.load_reference()
    return monitoring.generate_evidently_report(reference, current, report_path())
