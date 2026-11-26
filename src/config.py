"""Central configuration.

Every path can be overridden with an environment variable, so the same code runs
on your laptop, inside tests, in Docker and in CI without edits.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- #
# Dataset schema (IBM Telco Customer Churn)
# --------------------------------------------------------------------------- #
TARGET = "Churn"
ID_COLUMN = "customerID"

# Order matters: this is the column order the model is trained and served with.
FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

# Allowed values for every categorical feature. Used by the data validation,
# the API schema and the Streamlit form.
CATEGORIES = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No phone service", "No", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No internet service", "No", "Yes"],
    "OnlineBackup": ["No internet service", "No", "Yes"],
    "DeviceProtection": ["No internet service", "No", "Yes"],
    "TechSupport": ["No internet service", "No", "Yes"],
    "StreamingTV": ["No internet service", "No", "Yes"],
    "StreamingMovies": ["No internet service", "No", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
CATEGORICAL_FEATURES = [c for c in FEATURES if c in CATEGORIES]

# Services that only exist when the customer has internet.
INTERNET_DEPENDENT = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Sanity ranges used by data validation.
NUMERIC_RANGES = {
    "SeniorCitizen": (0, 1),
    "tenure": (0, 120),
    "MonthlyCharges": (0, 300),
    "TotalCharges": (0, 50_000),
}

LABELS = {1: "Likely to Churn", 0: "Not Likely to Churn"}

# --------------------------------------------------------------------------- #
# File names inside the model directory
# --------------------------------------------------------------------------- #
MODEL_FILE = "churn_pipeline.joblib"
METRICS_FILE = "metrics.json"
IMPORTANCE_FILE = "feature_importance.csv"
IMPORTANCE_DETAIL_FILE = "feature_importance_detailed.csv"
REFERENCE_FILE = "reference_data.csv"

MLFLOW_EXPERIMENT = "telco-churn"
MLFLOW_MODEL_NAME = "churn-random-forest"


# --------------------------------------------------------------------------- #
# Paths / settings (functions, so tests can change environment variables)
# --------------------------------------------------------------------------- #
def data_path() -> Path:
    return Path(os.getenv("CHURN_DATA_PATH", ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"))


def model_dir() -> Path:
    return Path(os.getenv("CHURN_MODEL_DIR", ROOT / "models"))


def db_path() -> Path:
    return Path(os.getenv("CHURN_DB_PATH", ROOT / "data" / "predictions.db"))


def reports_dir() -> Path:
    return Path(os.getenv("CHURN_REPORTS_DIR", ROOT / "reports"))


def threshold() -> float:
    """Probability at or above which a customer is labelled 'Likely to Churn'."""
    return float(os.getenv("CHURN_THRESHOLD", "0.5"))


def mlflow_tracking_uri() -> str:
    default = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    return os.getenv("MLFLOW_TRACKING_URI", default)


def mlflow_artifact_root() -> Path:
    return Path(os.getenv("MLFLOW_ARTIFACT_ROOT", ROOT / "mlartifacts"))
