"""Shared fixtures.

The whole test-suite runs on a small synthetic dataset and writes everything
(model, database, reports) to a temporary folder, so it never touches your real
data/ or models/ folders and it works in CI without the Kaggle file.
"""
import pytest

from src import make_sample_data, train


@pytest.fixture(scope="session", autouse=True)
def trained_env(tmp_path_factory):
    base = tmp_path_factory.mktemp("churn")
    data_path = base / "sample.csv"
    raw = make_sample_data.make_sample_data(1500, seed=0)
    raw.to_csv(data_path, index=False)

    model_dir = base / "models"
    mp = pytest.MonkeyPatch()
    mp.setenv("CHURN_MODEL_DIR", str(model_dir))
    mp.setenv("CHURN_DB_PATH", str(base / "predictions.db"))
    mp.setenv("CHURN_REPORTS_DIR", str(base / "reports"))
    mp.delenv("API_URL", raising=False)

    info = train.train(data_path=data_path, model_dir=model_dir, n_estimators=60, use_mlflow=False)
    yield {"base": base, "data_path": data_path, "model_dir": model_dir, "info": info, "raw": raw}
    mp.undo()


@pytest.fixture()
def fresh_db(tmp_path, monkeypatch):
    """An empty prediction-history database for one test."""
    monkeypatch.setenv("CHURN_DB_PATH", str(tmp_path / "history.db"))
    return tmp_path / "history.db"


@pytest.fixture()
def customer():
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 5,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.5,
    }
