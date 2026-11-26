"""Data-drift detection: has the data the model sees in production changed?

Two ways are provided:

1. `feature_drift` / `drift_summary` : a light statistical check (no extra install).
      numeric features      -> Kolmogorov-Smirnov test
      categorical features  -> chi-square test
   A feature "drifts" when p-value < alpha.

2. `generate_evidently_report` : a full HTML report with Evidently AI (optional install).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from src import config


def _labels(series: pd.Series, numeric: bool) -> pd.Series:
    """Turn a column into comparable string labels (so 1, 1.0 and '1' match)."""
    if numeric:
        return series.astype(float).round().astype(int).astype(str)
    return series.astype(str)


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    rows = []
    for col in config.FEATURES:
        ref = reference[col].dropna()
        cur = current[col].dropna()

        binary_numeric = col in config.NUMERIC_FEATURES and ref.nunique() <= 2
        if col in config.CATEGORICAL_FEATURES or binary_numeric:
            test = "chi-square"
            ref_l, cur_l = _labels(ref, binary_numeric), _labels(cur, binary_numeric)
            categories = sorted(set(ref_l) | set(cur_l))
            table = np.array(
                [
                    ref_l.value_counts().reindex(categories, fill_value=0).to_numpy(),
                    cur_l.value_counts().reindex(categories, fill_value=0).to_numpy(),
                ]
            )
            table = table[:, table.sum(axis=0) > 0]
            if table.shape[1] < 2:
                statistic, p_value = 0.0, 1.0
            else:
                statistic, p_value = chi2_contingency(table)[:2]
        else:
            test = "ks"
            result = ks_2samp(ref.astype(float), cur.astype(float))
            statistic, p_value = result.statistic, result.pvalue

        rows.append(
            {
                "feature": col,
                "test": test,
                "statistic": round(float(statistic), 4),
                "p_value": round(float(p_value), 6),
                "drift_detected": bool(p_value < alpha),
            }
        )
    return pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)


def drift_summary(table: pd.DataFrame, share_threshold: float = 0.3) -> Dict:
    """Dataset-level verdict: drift if at least `share_threshold` of the features drifted.

    0.3 (about 6 of the 19 features) is a deliberately sensitive alert level for a course
    project; with ~19 tests at alpha=0.05 you expect roughly one false alarm, far below it.
    """
    n_features = int(len(table))
    n_drifted = int(table["drift_detected"].sum())
    share = n_drifted / n_features if n_features else 0.0
    return {
        "n_features": n_features,
        "n_drifted": n_drifted,
        "share_drifted": round(share, 3),
        "share_threshold": share_threshold,
        "dataset_drift": bool(share >= share_threshold),
    }


def generate_evidently_report(reference: pd.DataFrame, current: pd.DataFrame, out_path: Path) -> Path:
    """Write an Evidently data-drift report (HTML). Needs `pip install evidently`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ref, cur = reference[config.FEATURES].copy(), current[config.FEATURES].copy()

    try:  # Evidently >= 0.7
        from evidently import Report
        from evidently.presets import DataDriftPreset

        snapshot = Report([DataDriftPreset()]).run(current_data=cur, reference_data=ref)
        snapshot.save_html(str(out_path))
        return out_path
    except ImportError:
        pass

    try:  # Evidently 0.4.x - 0.6.x
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref, current_data=cur)
        report.save_html(str(out_path))
        return out_path
    except ImportError as exc:
        raise RuntimeError("Evidently is not installed. Run:  pip install evidently") from exc
