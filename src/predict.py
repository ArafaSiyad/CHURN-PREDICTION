"""Load the trained pipeline and turn customer records into predictions."""
from __future__ import annotations

import json
from typing import Dict, List

import joblib
import pandas as pd

from src import config


class ModelNotFoundError(RuntimeError):
    """Raised when no trained model exists yet."""


_cache: dict = {}


def load_model():
    """Load the pipeline. Re-loads automatically when the file changes (retrain = no restart)."""
    path = config.model_dir() / config.MODEL_FILE
    if not path.exists():
        raise ModelNotFoundError(
            f"No trained model found at {path}. Train one first with:  python -m src.train"
        )
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _cache:
        _cache.clear()
        _cache[key] = joblib.load(path)
    return _cache[key]


def model_info() -> dict:
    path = config.model_dir() / config.METRICS_FILE
    if not path.exists():
        raise ModelNotFoundError(f"No model metadata found at {path}. Train a model first.")
    return json.loads(path.read_text())


def model_version() -> str:
    try:
        return str(model_info().get("model_version", "unknown"))
    except ModelNotFoundError:
        return "unknown"


def feature_importance() -> pd.DataFrame:
    path = config.model_dir() / config.IMPORTANCE_FILE
    if not path.exists():
        raise ModelNotFoundError(f"No feature importance file at {path}. Train a model first.")
    return pd.read_csv(path)


def normalize_record(record: Dict) -> Dict:
    """Make a customer record internally consistent before predicting.

    * no internet  -> internet add-ons must be 'No internet service'
    * no phone     -> MultipleLines must be 'No phone service'
    * TotalCharges missing -> estimate as tenure * MonthlyCharges
    """
    rec = {k: record.get(k) for k in config.FEATURES}

    if rec["InternetService"] == "No":
        for col in config.INTERNET_DEPENDENT:
            rec[col] = "No internet service"
    else:
        for col in config.INTERNET_DEPENDENT:
            if rec[col] == "No internet service":
                rec[col] = "No"

    if rec["PhoneService"] == "No":
        rec["MultipleLines"] = "No phone service"
    elif rec["MultipleLines"] == "No phone service":
        rec["MultipleLines"] = "No"

    if rec["TotalCharges"] is None or pd.isna(rec["TotalCharges"]):
        rec["TotalCharges"] = round(float(rec["tenure"]) * float(rec["MonthlyCharges"]), 2)

    rec["SeniorCitizen"] = int(rec["SeniorCitizen"])
    rec["tenure"] = int(rec["tenure"])
    rec["MonthlyCharges"] = float(rec["MonthlyCharges"])
    rec["TotalCharges"] = float(rec["TotalCharges"])
    return rec


def to_frame(records: List[Dict]) -> pd.DataFrame:
    return pd.DataFrame(records, columns=config.FEATURES)


def predict_records(records: List[Dict]) -> List[Dict]:
    """Predict for already-normalized records. Returns one result dict per record."""
    model = load_model()
    thr = config.threshold()
    positive = list(model.classes_).index(1)
    proba = model.predict_proba(to_frame(records))[:, positive]

    results = []
    for p in proba:
        pred = int(p >= thr)
        results.append(
            {
                "probability": round(float(p), 4),
                "prediction": pred,
                "label": config.LABELS[pred],
                "threshold": thr,
            }
        )
    return results


def predict_one(record: Dict) -> Dict:
    return predict_records([normalize_record(record)])[0]
