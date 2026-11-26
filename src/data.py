"""Loading, cleaning and validating the Telco churn data."""
from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from src import config


class DataValidationError(ValueError):
    """Raised when a dataframe does not match the expected schema."""


def load_raw(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the known quirks of the Telco dataset.

    * text columns can contain stray spaces
    * TotalCharges is text and is blank (" ") for customers with tenure 0
    """
    df = df.copy()

    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype(str).str.strip()

    for col in config.NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Blank TotalCharges -> tenure * MonthlyCharges (which is 0 when tenure is 0).
    if {"TotalCharges", "tenure", "MonthlyCharges"} <= set(df.columns):
        df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"] * df["MonthlyCharges"])

    if "SeniorCitizen" in df.columns and df["SeniorCitizen"].notna().all():
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    return df


def find_problems(df: pd.DataFrame, require_target: bool = True) -> List[str]:
    """Return a list of human-readable data-quality problems (empty list = OK)."""
    problems: List[str] = []

    required = list(config.FEATURES) + ([config.TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        return [f"Missing columns: {missing}"]

    for col in config.FEATURES:
        n_null = int(df[col].isna().sum())
        if n_null:
            problems.append(f"{col}: {n_null} missing values")

    for col, allowed in config.CATEGORIES.items():
        bad = sorted(set(df[col].dropna().astype(str)) - set(allowed))
        if bad:
            problems.append(f"{col}: unexpected values {bad}")

    for col, (low, high) in config.NUMERIC_RANGES.items():
        values = df[col].dropna()
        n_bad = int(((values < low) | (values > high)).sum())
        if n_bad:
            problems.append(f"{col}: {n_bad} values outside [{low}, {high}]")

    if require_target:
        bad_target = sorted(set(df[config.TARGET].dropna().astype(str)) - {"Yes", "No"})
        if bad_target:
            problems.append(f"{config.TARGET}: unexpected values {bad_target}")
        if df[config.TARGET].isna().any():
            problems.append(f"{config.TARGET}: contains missing values")

    return problems


def validate(df: pd.DataFrame, require_target: bool = True) -> None:
    problems = find_problems(df, require_target=require_target)
    if problems:
        raise DataValidationError("Data validation failed:\n - " + "\n - ".join(problems))
