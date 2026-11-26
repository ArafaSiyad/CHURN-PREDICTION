"""MLflow integration: a training run must create a tracked run and a registered model."""
import pytest

mlflow = pytest.importorskip("mlflow")

from src import config, train  # noqa: E402


def test_training_logs_run_and_registers_model(trained_env, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(tmp_path / "artifacts"))

    info = train.train(
        data_path=trained_env["data_path"],
        model_dir=tmp_path / "models",
        n_estimators=20,
        use_mlflow=True,
        run_name="pytest-run",
    )

    client = mlflow.tracking.MlflowClient(tracking_uri=config.mlflow_tracking_uri())
    run = client.get_run(info["mlflow_run_id"])
    assert run.data.metrics["roc_auc"] == pytest.approx(info["metrics"]["roc_auc"])
    assert run.data.params["n_estimators"] == "20"

    versions = client.search_model_versions(f"name='{config.MLFLOW_MODEL_NAME}'")
    assert len(versions) == 1
    assert info["model_version"] == f"v{versions[0].version}"
