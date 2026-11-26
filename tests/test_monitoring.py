import pytest

from src import config, monitoring, service, simulate, stats


@pytest.fixture()
def reference():
    return stats.load_reference()


def test_same_distribution_is_not_drift(reference):
    current = reference.sample(400, random_state=1)
    table = monitoring.feature_drift(reference[config.FEATURES], current[config.FEATURES])
    summary = monitoring.drift_summary(table)
    assert not summary["dataset_drift"]
    assert summary["n_drifted"] <= 3  # a couple of false alarms are statistically normal


def test_shifted_customers_are_detected_as_drift(reference):
    shifted = simulate.generate_customers(reference, 300, drift=True, seed=3)
    import pandas as pd

    table = monitoring.feature_drift(reference[config.FEATURES], pd.DataFrame(shifted))
    flagged = set(table.loc[table["drift_detected"], "feature"])
    assert {"tenure", "MonthlyCharges", "Contract"} <= flagged
    assert monitoring.drift_summary(table)["dataset_drift"]


def test_service_reports_insufficient_data(fresh_db):
    result = service.get_drift()
    assert result["status"] == "insufficient_data"


def test_service_detects_drift_from_saved_predictions(fresh_db):
    simulate.run(n=80, drift=True, seed=5)
    result = service.get_drift()
    assert result["status"] == "ok"
    assert result["n_current"] == 80
    assert result["summary"]["dataset_drift"]


def test_service_normal_traffic_no_drift(fresh_db):
    simulate.run(n=150, drift=False, seed=6)
    assert not service.get_drift()["summary"]["dataset_drift"]
