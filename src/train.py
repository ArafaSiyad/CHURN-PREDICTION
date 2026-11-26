"""Train the Random Forest churn model and track the run with MLflow.

    python -m src.train                                  # real Telco CSV in data/
    python -m src.train --n-estimators 500 --max-depth 14 --run-name rf-bigger
    python -m src.train --data-path data/sample_telco.csv  # synthetic data
    python -m src.train --no-mlflow                      # skip experiment tracking

Outputs (in models/):
    churn_pipeline.joblib            preprocessing + Random Forest in ONE object
    metrics.json                     metrics, parameters, model version
    feature_importance.csv           importance per original feature (for the app)
    feature_importance_detailed.csv  importance per one-hot column
    reference_data.csv               cleaned training snapshot (stats page + drift reference)
"""
from __future__ import annotations

import argparse
import inspect
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src import config
from src.data import clean, load_raw, validate


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_pipeline(
    n_estimators: int = 300,
    max_depth: Optional[int] = 10,
    min_samples_leaf: int = 3,
    random_state: int = 42,
) -> Pipeline:
    """One-hot encode the categorical columns, pass numeric ones through, fit a Random Forest."""
    preprocess = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.CATEGORICAL_FEATURES),
            ("num", "passthrough", config.NUMERIC_FEATURES),
        ]
    )
    forest = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced_subsample",  # churn is the minority class
        n_jobs=-1,
        random_state=random_state,
    )
    return Pipeline([("prep", preprocess), ("model", forest)])


def evaluate(pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, threshold: float) -> Tuple[dict, list]:
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}
    return metrics, confusion_matrix(y_test, pred).tolist()


def feature_importances(pipe: Pipeline) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (importance per original feature, importance per one-hot column)."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    values = pipe.named_steps["model"].feature_importances_

    detailed = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names], "importance": values})

    def parent(name: str) -> str:
        matches = [c for c in config.FEATURES if name == c or name.startswith(c + "_")]
        return max(matches, key=len)

    detailed["parent"] = detailed["feature"].map(parent)
    aggregated = (
        detailed.groupby("parent", as_index=False)["importance"]
        .sum()
        .rename(columns={"parent": "feature"})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    detailed = detailed.sort_values("importance", ascending=False).reset_index(drop=True)
    return aggregated, detailed


# --------------------------------------------------------------------------- #
# MLflow
# --------------------------------------------------------------------------- #
def _log_to_mlflow(pipe, params, metrics, confusion, importance, X_train, run_name, version_tag):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(config.mlflow_tracking_uri())
    if mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(
            config.MLFLOW_EXPERIMENT, artifact_location=config.mlflow_artifact_root().resolve().as_uri()
        )
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tag("trained_at", version_tag)

        with tempfile.TemporaryDirectory() as tmp:
            fig, ax = plt.subplots(figsize=(7, 5))
            top = importance.head(12).iloc[::-1]
            ax.barh(top["feature"], top["importance"])
            ax.set_title("Feature importance (top 12)")
            ax.set_xlabel("importance")
            fig.tight_layout()
            fig.savefig(Path(tmp) / "feature_importance.png", dpi=120)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(4.5, 4))
            ax.imshow(confusion, cmap="Blues")
            ax.set_xticks([0, 1], ["Stay", "Churn"])
            ax.set_yticks([0, 1], ["Stay", "Churn"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, confusion[i][j], ha="center", va="center")
            ax.set_title("Confusion matrix (test set)")
            fig.tight_layout()
            fig.savefig(Path(tmp) / "confusion_matrix.png", dpi=120)
            plt.close(fig)

            importance.to_csv(Path(tmp) / "feature_importance.csv", index=False)
            mlflow.log_artifacts(tmp, artifact_path="evaluation")

        # Recent MLflow versions save sklearn models with skops, which refuses unknown types by
        # default. A Random Forest contains sklearn's Tree type; we trained this model ourselves,
        # so we explicitly trust that one type.
        extra = {}
        if "skops_trusted_types" in inspect.signature(mlflow.sklearn.log_model).parameters:
            extra["skops_trusted_types"] = ["sklearn.tree._tree.Tree"]

        info = mlflow.sklearn.log_model(
            pipe,
            name="model",
            input_example=X_train.head(5),
            registered_model_name=config.MLFLOW_MODEL_NAME,
            **extra,
        )
        registry_version = getattr(info, "registered_model_version", None)
        return run.info.run_id, registry_version


# --------------------------------------------------------------------------- #
# Training entry point
# --------------------------------------------------------------------------- #
def train(
    data_path: Optional[str | Path] = None,
    model_dir: Optional[str | Path] = None,
    n_estimators: int = 300,
    max_depth: Optional[int] = 10,
    min_samples_leaf: int = 3,
    test_size: float = 0.2,
    random_state: int = 42,
    use_mlflow: bool = True,
    run_name: Optional[str] = None,
) -> dict:
    data_path = Path(data_path) if data_path else config.data_path()
    model_dir = Path(model_dir) if model_dir else config.model_dir()
    model_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Download 'WA_Fn-UseC_-Telco-Customer-Churn.csv' from Kaggle (Telco Customer Churn) "
            "into the data/ folder, or pass --data-path. To just try the project, run:\n"
            "    python -m src.make_sample_data --out data/sample_telco.csv"
        )

    df = clean(load_raw(data_path))
    validate(df)  # stop early if the data is broken

    X = df[config.FEATURES]
    y = (df[config.TARGET] == "Yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    threshold = config.threshold()
    pipe = build_pipeline(n_estimators, max_depth, min_samples_leaf, random_state)
    pipe.fit(X_train, y_train)

    metrics, confusion = evaluate(pipe, X_test, y_test, threshold)
    importance, importance_detailed = feature_importances(pipe)

    params = {
        "model": "RandomForestClassifier",
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "class_weight": "balanced_subsample",
        "test_size": test_size,
        "random_state": random_state,
        "threshold": threshold,
        "n_train_rows": len(X_train),
        "n_test_rows": len(X_test),
        "data_file": data_path.name,
    }

    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    run_id, registry_version = None, None
    if use_mlflow:
        run_id, registry_version = _log_to_mlflow(
            pipe, params, metrics, confusion, importance, X_train, run_name, trained_at
        )

    model_version = f"v{registry_version}" if registry_version else datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    # ---- files used by the API / Streamlit app (these are what DVC versions) ----
    joblib.dump(pipe, model_dir / config.MODEL_FILE)
    importance.to_csv(model_dir / config.IMPORTANCE_FILE, index=False)
    importance_detailed.to_csv(model_dir / config.IMPORTANCE_DETAIL_FILE, index=False)
    df.drop(columns=[config.ID_COLUMN], errors="ignore").to_csv(model_dir / config.REFERENCE_FILE, index=False)

    info = {
        "model_version": model_version,
        "mlflow_run_id": run_id,
        "trained_at": trained_at,
        "metrics": metrics,
        "confusion_matrix": confusion,
        "params": params,
    }
    (model_dir / config.METRICS_FILE).write_text(json.dumps(info, indent=2))
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--min-samples-leaf", type=int, default=3)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--no-mlflow", action="store_true", help="skip MLflow tracking")
    args = parser.parse_args()

    info = train(
        data_path=args.data_path,
        model_dir=args.model_dir,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        test_size=args.test_size,
        random_state=args.seed,
        use_mlflow=not args.no_mlflow,
        run_name=args.run_name,
    )
    print(f"\nModel version : {info['model_version']}")
    print(f"MLflow run id : {info['mlflow_run_id']}")
    for name, value in info["metrics"].items():
        print(f"  {name:<10} {value:.4f}")


if __name__ == "__main__":
    main()
