"""Generate a synthetic dataset with the same columns as the Telco churn data.

Use it to try the whole project (or run the tests / CI) before you have the real
Kaggle file. For your final results, train on the real dataset.

    python -m src.make_sample_data --rows 3000 --out data/sample_telco.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_sample_data(n_rows: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_rows

    gender = rng.choice(["Female", "Male"], n)
    senior = rng.choice([0, 1], n, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], n, p=[0.30, 0.70])

    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24])
    tenure = np.where(contract == "Month-to-month", rng.integers(0, 45, n), rng.integers(8, 73, n))

    phone = rng.choice(["Yes", "No"], n, p=[0.90, 0.10])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])
    multiple = np.where(phone == "No", "No phone service", rng.choice(["Yes", "No"], n))

    def addon() -> np.ndarray:
        return np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n))

    online_sec, online_backup, device, tech, tv, movies = (addon() for _ in range(6))

    paperless = rng.choice(["Yes", "No"], n, p=[0.59, 0.41])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    n_addons = sum((x == "Yes").astype(int) for x in (online_sec, online_backup, device, tech, tv, movies))
    monthly = (
        np.where(phone == "Yes", 20, 0)
        + np.select([internet == "DSL", internet == "Fiber optic"], [25, 55], 0)
        + 5 * n_addons
        + 5 * (multiple == "Yes")
        + rng.normal(0, 3, n)
    ).clip(18.25, 119).round(2)
    total = (tenure * monthly * rng.uniform(0.95, 1.05, n)).round(2)

    logit = (
        -1.2
        + 1.5 * (contract == "Month-to-month")
        - 1.0 * (contract == "Two year")
        + 0.8 * (internet == "Fiber optic")
        - 0.04 * tenure
        + 0.012 * (monthly - 65)
        + 0.4 * senior
        + 0.5 * (payment == "Electronic check")
        - 0.5 * (tech == "Yes")
        - 0.4 * (online_sec == "Yes")
        + rng.normal(0, 0.5, n)
    )
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))

    return pd.DataFrame(
        {
            "customerID": [f"{i:05d}-SAMPL" for i in range(n)],
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": online_sec,
            "OnlineBackup": online_backup,
            "DeviceProtection": device,
            "TechSupport": tech,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            # Like the real file: TotalCharges is text and blank for tenure 0.
            "TotalCharges": [" " if t == 0 else str(v) for t, v in zip(tenure, total)],
            "Churn": np.where(churn, "Yes", "No"),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/sample_telco.csv"))
    args = parser.parse_args()

    df = make_sample_data(args.rows, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out} (churn rate {(df['Churn'] == 'Yes').mean():.1%})")


if __name__ == "__main__":
    main()
