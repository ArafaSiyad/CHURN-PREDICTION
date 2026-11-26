# Telco Customer Churn: Random Forest + Streamlit + FastAPI + MLOps

An end-to-end churn prediction product built on the IBM **Telco Customer Churn** dataset.

**Product features (phase 2 problem statement)**

- Random Forest model (scikit-learn pipeline, one object for preprocessing + model)
- Streamlit customer-information form -> **Likely to Churn / Not Likely to Churn**
- Churn probability, basic dataset statistics, feature importance
- Prediction history (saved in SQLite, downloadable as CSV)

**MLOps features (the "new update")**

| Need | Tool | Where in this repo |
|---|---|---|
| Experiment tracking + model registry | **MLflow** | `src/train.py` |
| Data + model versioning, reproducible pipeline | **DVC** | `dvc.yaml` |
| Code version control | **Git / GitHub** | whole repo |
| Consistent environment | **venv + Docker** | `requirements*.txt`, `Dockerfile`, `docker-compose.yml` |
| Data validation | built-in checks (Great Expectations optional) | `src/data.py` |
| Testing incl. performance gates | **pytest** | `tests/` |
| CI/CD | **GitHub Actions** | `.github/workflows/ci.yml` |
| Data-drift monitoring | KS / chi-square checks + **Evidently AI** | `src/monitoring.py`, Monitoring page |
| Monitoring dashboard | Streamlit Monitoring page + **Prometheus / Grafana** (optional) | `app/streamlit_app.py`, `monitoring/` |
| Smooth updates | model file is reloaded automatically after retraining | `src/predict.py` |
| Documentation | this README + FastAPI auto-docs at `/docs` | |

## Architecture

```mermaid
flowchart LR
    U[User] --> S[Streamlit app]
    S -->|HTTP| A[FastAPI backend]
    A --> M[(Random Forest pipeline)]
    A --> D[(SQLite prediction history)]
    A -->|/metrics| P[Prometheus] --> G[Grafana]
    D --> R[Drift check vs training data]
    T[train.py] -->|log runs + register model| F[MLflow]
    T --> M
    DV[DVC] -.versions.-> M
    DV -.versions.-> DS[(Telco CSV)]
    CI[GitHub Actions] -.runs tests + training smoke test.-> T
```

## Project structure

```
src/        config, data cleaning/validation, train, predict, db, stats, monitoring, simulate
api/        FastAPI backend (api/main.py)
app/        Streamlit front end (streamlit_app.py) + backend.py (API or local mode)
tests/      pytest suite (data, model, performance gates, API, DB, drift, MLflow, Streamlit)
data/       put the Telco CSV here (versioned by DVC)
models/     created by training (versioned by DVC)
monitoring/ Prometheus + Grafana config (optional)
```

## 1. Setup

Python 3.10 or newer.

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
pip install -r requirements-dev.txt
```

**Dataset:** download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle ("Telco Customer Churn") and put it in `data/`.

No dataset yet? Generate a synthetic stand-in with the same columns to try everything:

```bash
python -m src.make_sample_data --out data/sample_telco.csv
python -m src.train --data-path data/sample_telco.csv
```

(Use the real file for your final results.)

## 2. Train (with MLflow tracking)

```bash
python -m src.train
```

Run a few experiments, then compare them in the MLflow UI:

```bash
python -m src.train --n-estimators 100 --max-depth 6  --run-name rf-small
python -m src.train --n-estimators 300 --max-depth 10 --run-name rf-medium
python -m src.train --n-estimators 500 --max-depth 14 --run-name rf-large

mlflow ui --backend-store-uri sqlite:///mlflow.db     # open http://localhost:5000
```

Each run logs parameters, accuracy / precision / recall / F1 / ROC-AUC, a feature-importance plot, a confusion matrix, and the model itself (registered as `churn-random-forest`, version 1, 2, 3, ...). The **last** run you train is the one the app serves, so finish by training your best configuration. A running API / app picks up the new model automatically (no restart).

## 3. Run the product

Backend (terminal 1):

```bash
uvicorn api.main:app --reload --port 8000        # API docs: http://localhost:8000/docs
```

Frontend (terminal 2):

```bash
# Windows PowerShell:  $env:API_URL = "http://localhost:8000"
# macOS / Linux:       export API_URL=http://localhost:8000
streamlit run app/streamlit_app.py               # http://localhost:8501
```

If `API_URL` is not set, the app runs the same logic in-process (handy for quick checks); the sidebar shows which mode is active.

Pages: **Predict**, **Dataset Statistics**, **Model & Feature Importance**, **Prediction History**, **Monitoring**.

The decision threshold is 0.5 (`CHURN_THRESHOLD` environment variable to change it).

## 4. Data versioning with DVC

```bash
git init
pip install -r requirements-extra.txt
dvc init
dvc add data/WA_Fn-UseC_-Telco-Customer-Churn.csv
git add . && git commit -m "Initial project with DVC"

dvc repro                 # trains only if data or code changed
dvc metrics show          # metrics of the current model
dvc metrics diff HEAD~1   # compare with the previous commit
```

To keep large files off GitHub, add a DVC remote (a folder is enough for a course project): `dvc remote add -d storage ../dvc-storage` then `dvc push`.

## 5. Monitoring and drift

Every prediction is saved with its inputs. The Monitoring page compares those saved customers with the training data and flags features whose distribution changed (KS test for numbers, chi-square for categories, p < 0.05). The dataset is flagged when at least 30% of the features drift (`src/monitoring.py`).

To see it work without waiting for real traffic:

```bash
python -m src.simulate --n 100                   # normal traffic  -> no drift
python -m src.simulate --n 100 --drift           # shifted traffic -> drift detected
# or send through the API:  python -m src.simulate --n 100 --drift --api-url http://localhost:8000
```

Optional detailed HTML report: `pip install evidently`, then press **Generate Evidently report** on the Monitoring page.

### Prometheus + Grafana (optional)

The API exposes `/metrics`. With Docker: `docker compose --profile monitoring up --build`, then open Grafana at http://localhost:3000 (login `admin` / `admin`; the Prometheus data source is pre-configured). Useful queries for a dashboard panel:

```
rate(churn_predictions_total[1m])
histogram_quantile(0.95, rate(churn_prediction_latency_seconds_bucket[5m]))
sum(churn_predictions_total{label="Likely to Churn"}) / sum(churn_predictions_total)
```

## 6. Docker

```bash
python -m src.train                  # create ./models first
docker compose up --build            # API on :8000, Streamlit on :8501
```

`models/` and `data/` are mounted as volumes, so retraining on your machine updates the running containers. If the model was trained with a different scikit-learn version than the one in the image, retrain inside the container: `docker compose run --rm api python -m src.train`.

## 7. Tests and CI

```bash
pytest
```

42 tests cover data validation, model behaviour, **performance gates** (minimum ROC-AUC, maximum prediction latency), the API, the SQLite history, drift detection, MLflow logging, and a headless run of every Streamlit page. They use a synthetic dataset, so they run anywhere. GitHub Actions (`.github/workflows/ci.yml`) runs the tests, a training smoke test with MLflow, and a Docker build on every push.

## 8. Suggested demo for your presentation

1. Show the architecture diagram above.
2. Train two or three configurations; show the MLflow comparison table and the model registry.
3. Make a prediction in Streamlit; show the probability, feature importance and history.
4. `python -m src.simulate --n 100`, then `--drift`; show the Monitoring page flip to "Drift detected".
5. Show `dvc repro` skipping when nothing changed, and `dvc metrics diff`.
6. Push a commit and show the green GitHub Actions run.

## Notes

- `TotalCharges` is optional in the form (0 = estimated as tenure x monthly charges). The add-on services are set to "No internet service" automatically when a customer has no internet.
- Great Expectations is not required: `src/data.py` does the same checks (schema, allowed values, ranges, missing values) with no extra install. If your instructor wants Great Expectations specifically, it can wrap those same rules.
- Training uses `class_weight="balanced_subsample"` because only about a quarter of customers churn.
