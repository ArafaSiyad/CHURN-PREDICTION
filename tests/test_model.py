"""Model behaviour and 'performance testing' (quality + speed gates)."""
import time

import numpy as np
import pytest

from src import config, predict
from src.predict import ModelNotFoundError

MIN_ROC_AUC = 0.70          # quality gate: fail CI if the model gets worse than this
MAX_SINGLE_PREDICTION_S = 0.5


def test_metrics_file_has_expected_keys(trained_env):
    info = trained_env["info"]
    assert set(info["metrics"]) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert info["params"]["model"] == "RandomForestClassifier"


def test_model_quality_gate(trained_env):
    assert trained_env["info"]["metrics"]["roc_auc"] >= MIN_ROC_AUC


def test_probabilities_are_valid(customer):
    result = predict.predict_one(customer)
    assert 0.0 <= result["probability"] <= 1.0
    assert result["prediction"] in (0, 1)
    assert result["label"] in config.LABELS.values()


def test_label_matches_threshold(customer):
    result = predict.predict_one(customer)
    assert (result["probability"] >= result["threshold"]) == (result["prediction"] == 1)


def test_risky_customer_scores_higher_than_loyal_customer(customer):
    risky = dict(customer, Contract="Month-to-month", tenure=2, PaymentMethod="Electronic check")
    loyal = dict(
        customer,
        Contract="Two year",
        tenure=60,
        PaymentMethod="Credit card (automatic)",
        TechSupport="Yes",
        OnlineSecurity="Yes",
    )
    assert predict.predict_one(risky)["probability"] > predict.predict_one(loyal)["probability"]


def test_normalization_makes_inputs_consistent(customer):
    no_internet = predict.normalize_record(dict(customer, InternetService="No", TechSupport="Yes"))
    assert no_internet["TechSupport"] == "No internet service"

    no_phone = predict.normalize_record(dict(customer, PhoneService="No", MultipleLines="Yes"))
    assert no_phone["MultipleLines"] == "No phone service"

    estimated = predict.normalize_record(dict(customer, tenure=10, MonthlyCharges=50.0))
    assert estimated["TotalCharges"] == 500.0


def test_feature_importance_sums_to_one(trained_env):
    importance = predict.feature_importance()
    assert set(importance["feature"]) == set(config.FEATURES)
    assert importance["importance"].sum() == pytest.approx(1.0, abs=1e-6)


def test_single_prediction_is_fast(customer):
    predict.predict_one(customer)  # warm-up (loads the model)
    start = time.perf_counter()
    for _ in range(10):
        predict.predict_one(customer)
    average = (time.perf_counter() - start) / 10
    assert average < MAX_SINGLE_PREDICTION_S, f"average prediction took {average:.3f}s"


def test_batch_of_500_is_fast(trained_env):
    from src.data import clean

    df = clean(trained_env["raw"]).head(500)
    records = [predict.normalize_record(r) for r in df[config.FEATURES].to_dict("records")]
    start = time.perf_counter()
    results = predict.predict_records(records)
    assert time.perf_counter() - start < 3.0
    assert len(results) == 500
    assert np.all([0 <= r["probability"] <= 1 for r in results])


def test_missing_model_gives_clear_error(tmp_path, monkeypatch, customer):
    monkeypatch.setenv("CHURN_MODEL_DIR", str(tmp_path / "nothing_here"))
    with pytest.raises(ModelNotFoundError):
        predict.predict_one(customer)
