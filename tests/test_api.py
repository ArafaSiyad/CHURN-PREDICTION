import typing

import pytest
from fastapi.testclient import TestClient

from api.main import CustomerInput, app
from src import config


@pytest.fixture()
def client(fresh_db):
    return TestClient(app)


def test_api_schema_matches_config():
    """The API's allowed values must stay in sync with src/config.py."""
    hints = typing.get_type_hints(CustomerInput)
    for column, allowed in config.CATEGORIES.items():
        assert set(typing.get_args(hints[column])) == set(allowed), column
    assert set(CustomerInput.model_fields) == set(config.FEATURES)


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "model_loaded": True}


def test_predict_endpoint(client, customer):
    response = client.post("/predict", json=customer)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["probability"] <= 1
    assert body["label"] in config.LABELS.values()
    assert body["id"] == 1


def test_predict_rejects_invalid_input(client, customer):
    assert client.post("/predict", json=dict(customer, tenure=-1)).status_code == 422
    assert client.post("/predict", json=dict(customer, Contract="Weekly")).status_code == 422
    bad = dict(customer)
    del bad["gender"]
    assert client.post("/predict", json=bad).status_code == 422


def test_history_endpoint(client, customer):
    client.post("/predict", json=customer)
    client.post("/predict", json=dict(customer, tenure=40))
    rows = client.get("/history", params={"limit": 10}).json()
    assert len(rows) == 2
    assert rows[0]["tenure"] == 40  # newest first


def test_stats_model_info_and_importance(client):
    stats = client.get("/stats").json()
    assert stats["n_customers"] > 0 and 0 < stats["churn_rate"] < 100
    assert "Contract" in stats["churn_by"]

    info = client.get("/model-info").json()
    assert "roc_auc" in info["metrics"]

    importance = client.get("/feature-importance").json()
    assert len(importance) == len(config.FEATURES)


def test_drift_endpoint_needs_enough_data(client):
    assert client.get("/drift").json()["status"] == "insufficient_data"


def test_prometheus_metrics_exposed(client, customer):
    client.post("/predict", json=customer)
    text = client.get("/metrics").text
    assert "churn_predictions_total" in text
    assert "churn_prediction_latency_seconds" in text


def test_missing_model_returns_503(client, customer, tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_MODEL_DIR", str(tmp_path / "empty"))
    response = client.post("/predict", json=customer)
    assert response.status_code == 503
    assert "train" in response.json()["detail"].lower()
