import os

from fastapi.testclient import TestClient

os.environ["API_TESTING"] = "1"

import api


class DummyModel:
    def predict(self, features):
        return [0.75]


def transaction_payload():
    return {
        "transaction_id": "tx_api_1",
        "timestamp": "2026-01-01T12:30:00Z",
        "amount_mad": 2500.0,
        "marchand": "electronique",
        "pays": "MA",
        "heure": 12,
    }


def test_api_health_reports_loaded_model():
    api.STATE.model = DummyModel()
    api.STATE.model_name = "fraud-detector"
    api.STATE.model_version = "3"
    with TestClient(api.app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_api_predict_returns_alert_and_metrics():
    api.STATE.threshold = 0.5
    with TestClient(api.app) as client:
        api.STATE.model = DummyModel()
        api.STATE.model_name = "fraud-detector"
        api.STATE.model_version = "test"
        response = client.post("/predict", json=transaction_payload())
        metrics = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["fraud_probability"] == 0.75
    assert body["alert"] is True
    assert metrics.json()["predictions_total"] >= 1


def test_api_rejects_invalid_transaction():
    api.STATE.model = DummyModel()
    payload = transaction_payload()
    payload["amount_mad"] = -1
    with TestClient(api.app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422
