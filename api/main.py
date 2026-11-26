"""FastAPI backend.

    uvicorn api.main:app --reload --port 8000
    Interactive docs: http://localhost:8000/docs
"""
from __future__ import annotations

from typing import List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from src import config, service
from src.predict import ModelNotFoundError

app = FastAPI(
    title="Telco Churn Prediction API",
    description="Random Forest churn model with prediction history and drift monitoring.",
    version="1.0.0",
)

# --------------------------------------------------------------------------- #
# Prometheus metrics (scraped at /metrics)
# --------------------------------------------------------------------------- #
PREDICTIONS = Counter("churn_predictions_total", "Predictions served", ["label"])
LATENCY = Histogram("churn_prediction_latency_seconds", "Time to produce one prediction")
PROBABILITY = Histogram(
    "churn_probability",
    "Distribution of predicted churn probabilities",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class CustomerInput(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )

    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1, description="1 = senior citizen")
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=120, description="months with the company")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["No phone service", "No", "Yes"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["No internet service", "No", "Yes"]
    OnlineBackup: Literal["No internet service", "No", "Yes"]
    DeviceProtection: Literal["No internet service", "No", "Yes"]
    TechSupport: Literal["No internet service", "No", "Yes"]
    StreamingTV: Literal["No internet service", "No", "Yes"]
    StreamingMovies: Literal["No internet service", "No", "Yes"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ]
    MonthlyCharges: float = Field(ge=0, le=300)
    TotalCharges: Optional[float] = Field(default=None, ge=0, description="optional; estimated if omitted")


class PredictionOut(BaseModel):
    id: int
    prediction: int = Field(description="1 = Likely to Churn, 0 = Not Likely to Churn")
    label: str
    probability: float
    threshold: float
    model_version: str


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
@app.exception_handler(ModelNotFoundError)
async def model_not_found_handler(request: Request, exc: ModelNotFoundError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health")
def health():
    model_loaded = (config.model_dir() / config.MODEL_FILE).exists()
    return {"status": "ok", "model_loaded": model_loaded}


@app.post("/predict", response_model=PredictionOut)
def predict(customer: CustomerInput):
    with LATENCY.time():
        result = service.predict_and_log(customer.model_dump())
    PREDICTIONS.labels(label=result["label"]).inc()
    PROBABILITY.observe(result["probability"])
    return result


@app.get("/history")
def history(limit: int = Query(200, ge=1, le=5000)):
    df = service.get_history(limit)
    return df.astype(object).where(pd.notna(df), None).to_dict("records")


@app.get("/stats")
def stats():
    return service.get_stats()


@app.get("/model-info")
def model_info():
    return service.get_model_info()


@app.get("/feature-importance")
def feature_importance():
    return service.get_feature_importance()


@app.get("/drift")
def drift(min_rows: int = Query(service.MIN_ROWS_FOR_DRIFT, ge=2)):
    return service.get_drift(min_rows)


@app.post("/drift/report")
def create_drift_report(min_rows: int = Query(service.MIN_ROWS_FOR_DRIFT, ge=2)):
    try:
        path = service.generate_drift_report(min_rows)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:  # Evidently not installed
        raise HTTPException(status_code=501, detail=str(exc))
    return {"status": "ok", "path": str(path)}


@app.get("/drift/report/html", response_class=HTMLResponse)
def drift_report_html():
    path = service.report_path()
    if not path.exists():
        raise HTTPException(status_code=404, detail="No drift report yet. POST /drift/report first.")
    return path.read_text(encoding="utf-8")


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
