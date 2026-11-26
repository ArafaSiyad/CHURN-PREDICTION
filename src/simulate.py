"""Create fake customer traffic so the History and Monitoring pages have something to show.

    python -m src.simulate --n 200                       # normal traffic (same as training data)
    python -m src.simulate --n 200 --drift               # shifted traffic -> drift gets detected
    python -m src.simulate --n 200 --api-url http://localhost:8000   # send through the API

Without --api-url the predictions are written straight to the local SQLite database.
"""
from __future__ import annotations

import argparse
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src import config


def generate_customers(reference: pd.DataFrame, n: int, drift: bool = False, seed: Optional[int] = None) -> List[Dict]:
    """Sample customers from the training data; optionally shift them so drift appears."""
    rng = np.random.default_rng(seed)
    sample = reference[config.FEATURES].sample(n, replace=True, random_state=seed).reset_index(drop=True)

    if drift:
        # Newer, pricier, month-to-month fibre customers: a very different population.
        sample["MonthlyCharges"] = (sample["MonthlyCharges"] * 1.35 + 5).clip(upper=200).round(2)
        sample["tenure"] = (sample["tenure"] * 0.4).round().astype(int)
        sample["TotalCharges"] = (sample["tenure"] * sample["MonthlyCharges"]).round(2)
        sample.loc[rng.random(n) < 0.8, "Contract"] = "Month-to-month"
        sample.loc[rng.random(n) < 0.7, "InternetService"] = "Fiber optic"
        sample.loc[rng.random(n) < 0.6, "PaymentMethod"] = "Electronic check"

    return sample.to_dict("records")


def run(n: int = 100, drift: bool = False, api_url: Optional[str] = None, seed: Optional[int] = None) -> int:
    from src import stats

    reference = stats.load_reference()
    customers = generate_customers(reference, n, drift=drift, seed=seed)

    if api_url:
        import requests

        for customer in customers:
            response = requests.post(f"{api_url.rstrip('/')}/predict", json=customer, timeout=30)
            response.raise_for_status()
    else:
        from src import service

        for customer in customers:
            service.predict_and_log(customer)
    return len(customers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=100, help="number of customers to simulate")
    parser.add_argument("--drift", action="store_true", help="shift the data so drift is detected")
    parser.add_argument("--api-url", type=str, default=None, help="e.g. http://localhost:8000")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    sent = run(args.n, drift=args.drift, api_url=args.api_url, seed=args.seed)
    kind = "drifted" if args.drift else "normal"
    print(f"Simulated {sent} {kind} predictions" + (f" via {args.api_url}" if args.api_url else " (local database)"))


if __name__ == "__main__":
    main()
