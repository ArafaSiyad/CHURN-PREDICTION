"""How the Streamlit app talks to the backend.

* If the API_URL environment variable is set  -> HTTP calls to the FastAPI service (front end / back end split)
* Otherwise                                     -> calls the same logic directly (handy for quick local runs)
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import pandas as pd


class BackendError(Exception):
    """A problem the user should see (API down, no model trained yet, ...)."""


def api_url() -> str:
    return os.getenv("API_URL", "").rstrip("/")


def mode() -> str:
    return f"API ({api_url()})" if api_url() else "local (no API)"


# ----------------------------- HTTP helpers --------------------------------- #
def _request(method: str, path: str, **kwargs):
    import requests

    try:
        response = requests.request(method, f"{api_url()}{path}", timeout=60, **kwargs)
    except requests.exceptions.RequestException as exc:
        raise BackendError(f"Cannot reach the API at {api_url()}. Is it running? ({exc.__class__.__name__})") from exc
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise BackendError(f"API error {response.status_code}: {detail}")
    return response


def _local(func, *args, **kwargs):
    from src.predict import ModelNotFoundError

    try:
        return func(*args, **kwargs)
    except ModelNotFoundError as exc:
        raise BackendError(str(exc)) from exc


# ----------------------------- operations ----------------------------------- #
def predict(record: Dict) -> Dict:
    if api_url():
        return _request("POST", "/predict", json=record).json()
    from src import service

    return _local(service.predict_and_log, record)


def history(limit: int = 500) -> pd.DataFrame:
    if api_url():
        return pd.DataFrame(_request("GET", "/history", params={"limit": limit}).json())
    from src import service

    return _local(service.get_history, limit)


def stats() -> Dict:
    if api_url():
        return _request("GET", "/stats").json()
    from src import service

    return _local(service.get_stats)


def model_info() -> Dict:
    if api_url():
        return _request("GET", "/model-info").json()
    from src import service

    return _local(service.get_model_info)


def feature_importance() -> pd.DataFrame:
    if api_url():
        return pd.DataFrame(_request("GET", "/feature-importance").json())
    from src import service

    return pd.DataFrame(_local(service.get_feature_importance))


def drift() -> Dict:
    if api_url():
        return _request("GET", "/drift").json()
    from src import service

    return _local(service.get_drift)


def drift_report_html() -> Optional[str]:
    """Build the Evidently report and return its HTML (None if it could not be built)."""
    if api_url():
        _request("POST", "/drift/report")
        return _request("GET", "/drift/report/html").text
    from src import service

    try:
        path = _local(service.generate_drift_report)
    except (RuntimeError, ValueError) as exc:
        raise BackendError(str(exc)) from exc
    return path.read_text(encoding="utf-8")
