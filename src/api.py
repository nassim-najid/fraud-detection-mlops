#!/usr/bin/env python3
"""API HTTP minimale pour le scoring de fraude."""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import load_alert_threshold
from features import build_features


class Transaction(BaseModel):
    transaction_id: str = Field(min_length=1)
    timestamp: str
    amount_mad: float = Field(gt=0, le=50000)
    marchand: str
    pays: str = Field(min_length=2, max_length=2)
    heure: int = Field(ge=0, le=23)


class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: float
    alert: bool
    model_name: str
    model_version: str


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool


class ApiState:
    def __init__(self) -> None:
        self.model = None
        self.model_name = os.getenv("MODEL_NAME", "fraud-detector")
        self.model_version = "unknown"
        self.threshold = float(os.getenv("ALERT_THRESHOLD", load_alert_threshold()))


STATE = ApiState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("API_TESTING") == "1":
        yield
        return

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5050"))
    try:
        STATE.model = mlflow.pyfunc.load_model(f"models:/{STATE.model_name}@production")
        from mlflow.tracking import MlflowClient
        STATE.model_version = MlflowClient().get_model_version_by_alias(
            STATE.model_name, "production"
        ).version
    except Exception as exc:
        print(f"Model loading failed: {exc}")
        STATE.model = None
    yield


app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=Health)
def health() -> Health:
    return Health(status="ok" if STATE.model is not None else "degraded",
                  model_loaded=STATE.model is not None)


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction) -> Prediction:
    if STATE.model is None:
        raise HTTPException(status_code=503, detail="Production model is not loaded")

    started = time.perf_counter()
    df = pd.DataFrame([transaction.model_dump()])
    features = build_features(df)
    output = STATE.model.predict(features)
    probability = float(__import__("numpy").asarray(output).reshape(-1)[0])

    # Prometheus-style metrics are also exposed in /metrics.
    app.state.last_latency_seconds = time.perf_counter() - started
    app.state.prediction_count = getattr(app.state, "prediction_count", 0) + 1
    app.state.alert_count = getattr(app.state, "alert_count", 0) + int(probability >= STATE.threshold)

    return Prediction(
        transaction_id=transaction.transaction_id,
        fraud_probability=probability,
        alert=probability >= STATE.threshold,
        model_name=STATE.model_name,
        model_version=STATE.model_version,
    )


@app.get("/model")
def model_info() -> dict:
    return {
        "name": STATE.model_name,
        "alias": "production",
        "version": STATE.model_version,
        "decision_threshold": STATE.threshold,
        "loaded": STATE.model is not None,
    }


@app.get("/metrics")
def metrics() -> dict:
    return {
        "predictions_total": getattr(app.state, "prediction_count", 0),
        "alerts_total": getattr(app.state, "alert_count", 0),
        "last_prediction_latency_seconds": getattr(app.state, "last_latency_seconds", 0.0),
    }
