"""Basic statistics about the customer base (for the 'Dataset Statistics' page)."""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

from src import config
from src.predict import ModelNotFoundError


def load_reference() -> pd.DataFrame:
    """The cleaned training snapshot written by src.train."""
    path = config.model_dir() / config.REFERENCE_FILE
    if not path.exists():
        raise ModelNotFoundError(f"No reference data at {path}. Train a model first:  python -m src.train")
    return pd.read_csv(path)


def _churn_rate_by(df: pd.DataFrame, column: str) -> List[Dict]:
    out = []
    for category, group in df.groupby(column, observed=True):
        out.append(
            {
                "category": str(category),
                "customers": int(len(group)),
                "churn_rate": round(float((group[config.TARGET] == "Yes").mean() * 100), 2),
            }
        )
    return out


def dataset_summary(df: pd.DataFrame) -> Dict:
    churned = df[config.TARGET] == "Yes"

    work = df.copy()
    work["tenure_group"] = pd.cut(
        work["tenure"],
        bins=[-1, 12, 24, 48, 1000],
        labels=["0-12 months", "13-24 months", "25-48 months", "49+ months"],
    )
    # keep the natural order of the tenure groups
    tenure_rows = _churn_rate_by(work, "tenure_group")

    numeric = {}
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        s = df[col]
        numeric[col] = {
            "mean": round(float(s.mean()), 2),
            "median": round(float(s.median()), 2),
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
        }

    return {
        "n_customers": int(len(df)),
        "n_churned": int(churned.sum()),
        "churn_rate": round(float(churned.mean() * 100), 2),
        "avg_tenure": round(float(df["tenure"].mean()), 1),
        "avg_monthly_charges": round(float(df["MonthlyCharges"].mean()), 2),
        "avg_total_charges": round(float(df["TotalCharges"].mean()), 2),
        "numeric_summary": numeric,
        "churn_by": {
            "Contract": _churn_rate_by(df, "Contract"),
            "InternetService": _churn_rate_by(df, "InternetService"),
            "PaymentMethod": _churn_rate_by(df, "PaymentMethod"),
            "Tenure group": tenure_rows,
        },
    }
